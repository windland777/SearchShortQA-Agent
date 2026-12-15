"""Compare scored runs on the questions they share (optionally restricted to an id list), paired against a reference.

  python -m eval.compare runs/ssqa-sft_test runs/ssqa-calib_test [--ids data/ssqa_test_300.ids] [--csv out.csv]

The first run is the reference. For each other run: accuracy difference with an exact McNemar test (correct vs not),
wrong-answer difference (McNemar), and the usual metrics. Also: --verl DUMPDIR compares the reference against a verl
eval dump (SearchShortQA val_gen) by question text (runtime consistency check).
"""
import argparse
import json
import math
import os

from eval.score import summarize


def load(run: str) -> dict:
    return {r["id"]: r for r in map(json.loads, open(os.path.join(run, "scored.jsonl"), encoding="utf-8"))}


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value (b, c = discordant counts)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ids")
    ap.add_argument("--csv")
    a = ap.parse_args()
    runs = {r.rstrip("/").split("/")[-1]: load(r) for r in a.runs}
    common = set.intersection(*[set(v) for v in runs.values()])
    if a.ids:
        common &= {l.strip() for l in open(a.ids) if l.strip()}
    common = sorted(common)
    names = list(runs)
    ref = runs[names[0]]
    rows = []
    for name in names:
        R = [runs[name][i] for i in common]
        m = summarize(R)
        row = {"run": name, **{k: m[k] for k in ("n", "acc", "acc_lo", "acc_hi", "abstain", "wrong", "fmtfail", "precision",
                                                 "F", "searches", "latency_p50", "latency_p95", "llm_s", "tool_s",
                                                 "prompt_tokens", "completion_tokens", "cost_cny_per_100q",
                                                 "tool_errors", "tool_retries", "has_cite", "cite_valid")}}
        if name != names[0]:
            cor = lambda r: r["label"] == "correct"
            b = sum(cor(ref[i]) and not cor(runs[name][i]) for i in common)
            c = sum(not cor(ref[i]) and cor(runs[name][i]) for i in common)
            wr = lambda r: r["label"] == "wrong"
            bw = sum(wr(ref[i]) and not wr(runs[name][i]) for i in common)
            cw = sum(not wr(ref[i]) and wr(runs[name][i]) for i in common)
            row.update({"d_acc": (c - b) / len(common), "p_acc": mcnemar(b, c), "d_wrong": (cw - bw) / len(common),
                        "p_wrong": mcnemar(bw, cw), "same_label": sum(ref[i]["label"] == runs[name][i]["label"]
                                                                      for i in common) / len(common)})
        rows.append(row)
    print(f"{len(common)} common questions; reference = {names[0]}")
    for r in rows:
        extra = (f" | d_acc {r['d_acc']:+.3f} (p={r['p_acc']:.3f}) d_wrong {r['d_wrong']:+.3f} (p={r['p_wrong']:.3f}) "
                 f"same_label {r['same_label']:.2f}") if "d_acc" in r else ""
        print(f"{r['run'][:28]:28s} acc {r['acc']:.3f} [{r['acc_lo']:.3f},{r['acc_hi']:.3f}] abstain {r['abstain']:.3f} "
              f"wrong {r['wrong']:.3f} prec {r['precision']:.3f} F {r['F']:.3f} srch {r['searches']:.2f} "
              f"p50/p95 {r['latency_p50']:.1f}/{r['latency_p95']:.1f}s cost/100q {r['cost_cny_per_100q']:.3f}{extra}")
    if a.csv:
        import pandas as pd
        pd.DataFrame(rows).to_csv(a.csv, index=False)


if __name__ == "__main__":
    main()
