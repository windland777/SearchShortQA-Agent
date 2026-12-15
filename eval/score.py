"""Judge a run directory and compute metrics.

  python -m eval.score runs/ssqa-sft_test [--max-judge-cost 0.5]

Labels (same definitions as the SearchShortQA record):
  correct  judge says A                     (acc_strict additionally requires the tag format to be valid for the
                                             tag protocol = the training-time metric; fc agents have no strict format)
  abstain  the fallback sentence, or judge says C (not attempted)
  fmtfail  no answer at all (tag protocol: also a broken format that was not judged correct)
  wrong    everything else
precision = acc / (1 - abstain); F = harmonic mean of acc and precision (SimpleQA).
Writes <run>/scored.jsonl and <run>/metrics.json.
"""
import argparse
import collections
import json
import math
import os
import statistics as st

from agent.answer import citation_stats, is_fallback, tag_format_ok
from eval.judge import Judge

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def label(r: dict) -> str:
    if r["verdict"] == "A" and (r["protocol"] != "tag" or r["format"] == 1.0):
        return "correct"
    if is_fallback(r["final_text"] or "") or r["verdict"] == "C":
        return "abstain"
    if r["answer"] is None or (r["protocol"] == "tag" and r["format"] == 0.0):
        return "fmtfail"
    return "wrong"


def summarize(R: list[dict]) -> dict:
    n = len(R)
    L = collections.Counter(r["label"] for r in R)
    acc, ab = L["correct"] / n, L["abstain"] / n
    prec = acc / max(1e-9, 1 - ab)
    lo, hi = wilson(L["correct"], n)
    lat = [r["latency_s"] for r in R]
    return {
        "n": n, "acc": acc, "acc_lo": lo, "acc_hi": hi,
        "acc_any_format": sum(r["verdict"] == "A" for r in R) / n,
        "abstain": ab, "wrong": L["wrong"] / n, "fmtfail": L["fmtfail"] / n,
        "precision": prec, "F": 2 * acc * prec / max(1e-9, acc + prec),
        "searches": st.mean(r["searches"] for r in R), "fetches": st.mean(r.get("fetches", 0) for r in R),
        "has_cite": st.mean(r["has_cite"] for r in R), "cite_valid": st.mean(r["cite_valid"] for r in R),
        "latency_mean": st.mean(lat), "latency_p50": pct(lat, .5), "latency_p95": pct(lat, .95),
        "llm_s": st.mean(r["llm_s"] for r in R), "tool_s": st.mean(r["tool_s"] for r in R),
        "llm_calls": st.mean(r["llm_calls"] for r in R),
        "prompt_tokens": st.mean(r["prompt_tokens"] for r in R),
        "completion_tokens": st.mean(r["completion_tokens"] for r in R),
        "cost_cny_per_100q": 100 * st.mean(r["cost_cny"] for r in R),
        "tool_errors": st.mean(r["tool_errors"] for r in R), "tool_retries": st.mean(r["tool_retries"] for r in R),
        "status_error": sum(r["status"] == "error" for r in R) / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--max-judge-cost", type=float, default=0.5)
    ap.add_argument("--judge-cache", default=os.path.join(ROOT, "cache", "judge_test.sqlite"))
    a = ap.parse_args()
    from agent.factory import load_config

    R = [json.loads(l) for l in open(os.path.join(a.run, "results.jsonl"), encoding="utf-8")]
    protocol = load_config()["agents"][R[0]["agent"]]["protocol"]
    for r in R:
        r["protocol"] = protocol
        r["format"] = tag_format_ok(r["final_text"] or "") if protocol == "tag" else float(r["answer"] is not None)
        # cited ids must exist in this run's tool outputs; for fc agents those are not part of the final text
        tool_text = "\n".join(e["data"].get("result", "") for e in r.get("events", []) if e["kind"] == "tool")
        final = r["final_text"] or ""
        if protocol == "fc" and "<answer>" in final:
            # fc models sometimes put <cite> after </answer>: count citations anywhere in the final message
            final = "<answer>" + final.replace("<answer>", "").replace("</answer>", "") + "</answer>"
        r["has_cite"], r["cite_valid"] = map(float, citation_stats(final + "\n" + tool_text))
    judge = Judge(a.judge_cache, max_cost_cny=a.max_judge_cost)
    verdicts = judge.grade_many([(r["question"], r["gold"], r["answer"]) for r in R])
    for r, v in zip(R, verdicts):
        r["verdict"] = v
        r["label"] = label(r)
    missing = sum(v is None for v in verdicts)
    print(f"judge: {judge.usage} est. cost CNY {judge.cost:.3f}" + (f" | {missing} verdicts MISSING" if missing else ""))
    with open(os.path.join(a.run, "scored.jsonl"), "w", encoding="utf-8") as f:
        for r in R:
            f.write(json.dumps({k: v for k, v in r.items() if k != "events"}, ensure_ascii=False) + "\n")
    m = {"all": summarize(R)}
    for s in sorted({r.get("source", "?") for r in R}):
        m[s] = summarize([r for r in R if r.get("source", "?") == s])
    m["judge_missing"] = missing
    json.dump(m, open(os.path.join(a.run, "metrics.json"), "w"), indent=1)
    for k, v in m.items():
        if isinstance(v, dict):
            print(f"{k[:12]:12s} n={v['n']:4d} acc={v['acc']:.3f} [{v['acc_lo']:.3f},{v['acc_hi']:.3f}] "
                  f"abstain={v['abstain']:.3f} wrong={v['wrong']:.3f} fmtfail={v['fmtfail']:.3f} prec={v['precision']:.3f} "
                  f"F={v['F']:.3f} srch={v['searches']:.2f} lat p50/p95={v['latency_p50']:.1f}/{v['latency_p95']:.1f}s "
                  f"cost/100q=CNY {v['cost_cny_per_100q']:.3f}")


if __name__ == "__main__":
    main()
