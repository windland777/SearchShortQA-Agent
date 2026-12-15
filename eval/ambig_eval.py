"""Does retrieved evidence make AmbigQA ambiguity detectable? (text-only vs evidence-based detection)

  python -m eval.ambig_eval prepare
  python -m eval.ambig_eval run --split val200 --mode text     --max-cost 0.3
  python -m eval.ambig_eval run --split val200 --mode evidence --max-cost 0.8
  python -m eval.ambig_eval report --split val200

Labels: AmbigQA multipleQAs = ambiguous (1), singleAnswer = clear (0). Splits come from the IntentDisambigRL record:
val200 (100 + 100) and test (1038, 500 + 538). `subset` = whether DeepSeek's text-only votes agreed with the label
(agree / conflict / unsure, IntentDisambigRL finding 7); `vote_score` = fraction of 4 text-only votes for "ambiguous"
with the IDA system prompt (the earlier baseline).
"""
import argparse
import asyncio
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IDA = os.environ.get("IDA_ROOT", os.path.join(ROOT, "..", "IntentDisambigRL"))


def prepare() -> None:
    import pandas as pd

    votes: dict = {}
    for l in open(os.path.join(IDA, "votes/deepseek-flash_t0.7.jsonl")):
        v = json.loads(l)
        votes.setdefault(v["id"], {})[v["k"]] = v["path"]
    sub = json.load(open(os.path.join(IDA, "data/vote_subsets.json")))
    where = {i: s for split in sub.values() for s, ids in split.items() for i in ids}
    for split, f in [("val200", "val200.parquet"), ("test", "test_full.parquet")]:
        d = pd.read_parquet(os.path.join(IDA, "data", f))
        with open(os.path.join(ROOT, "data", f"ambig_{split}.jsonl"), "w", encoding="utf-8") as out:
            for _, r in d.iterrows():
                e = r["extra_info"]
                gt = json.loads(r["reward_model"]["ground_truth"])
                qa = gt.get("qaPairs") or []
                pairs = [{"question": q, "answer": a} for p in qa for q, a in zip(p.get("question", []), p.get("answer", []))]
                v = votes.get(e["id"], {})
                out.write(json.dumps({
                    "id": e["id"], "question": e["question"], "label": int(e["type"] == "multipleQAs"),
                    "type": e["type"], "pairs": pairs, "nq_answer": e.get("nq_answer"),
                    "author_test": e.get("author_test") == "True", "subset": where.get(e["id"], "missing"),
                    "vote_score": (sum(x == "A" for x in v.values()) / len(v)) if len(v) == 4 else None,
                }, ensure_ascii=False) + "\n")
        print(split, len(d))


async def run(a) -> None:
    from agent.clarify import AmbiguityDetector
    from agent.factory import build_llm, load_config
    from agent.tools import MCPTools

    cfg = load_config()
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", f"ambig_{a.split}.jsonl"))]
    out_dir = os.path.join(ROOT, "runs", f"ambig_{a.split}_{a.mode}")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "results.jsonl")
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{a.split}/{a.mode}: {len(rows)} questions, {len(todo)} to run (cap CNY {a.max_cost})", flush=True)
    llm = build_llm(cfg["agents"][a.backend], max_cost_cny=a.max_cost)
    lock, sem, stopped = asyncio.Lock(), asyncio.Semaphore(a.concurrency), False
    async with MCPTools(cfg["defaults"]["mcp_url"], timeout=30) as tools:
        det = AmbiguityDetector(llm, tools, mode=a.mode)

        async def one(r):
            nonlocal stopped
            if stopped:
                return
            async with sem:
                try:
                    res = await det.detect(r["question"])
                except Exception as e:
                    if "BudgetExceeded" in type(e).__name__:
                        stopped = True
                        return
                    res = {"probability": None, "error": f"{type(e).__name__}: {str(e)[:200]}"}
            async with lock:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": r["id"], **res}, ensure_ascii=False) + "\n")

        await asyncio.gather(*[one(r) for r in todo])
    print(f"done; LLM usage {llm.total}" + (" | STOPPED at the cost cap" if stopped else ""))


def auc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def metrics(rows: list[dict], key: str, rng: random.Random, B: int = 1000) -> dict:
    R = [r for r in rows if r.get(key) is not None]
    pos = [r[key] for r in R if r["label"] == 1]
    neg = [r[key] for r in R if r["label"] == 0]
    boots = []
    for _ in range(B):
        boots.append(auc([rng.choice(pos) for _ in pos], [rng.choice(neg) for _ in neg]) if pos and neg else float("nan"))
    boots.sort()
    rec = sum(p >= 0.5 for p in pos) / max(1, len(pos))
    fpr = sum(q >= 0.5 for q in neg) / max(1, len(neg))
    return {"n": len(R), "auc": auc(pos, neg), "auc_lo": boots[int(.025 * B)], "auc_hi": boots[int(.975 * B)],
            "recall": rec, "fpr": fpr, "bal_acc": (rec + 1 - fpr) / 2}


def report(a) -> None:
    rows = {r["id"]: r for r in map(json.loads, open(os.path.join(ROOT, "data", f"ambig_{a.split}.jsonl")))}
    for mode in ("text", "evidence"):
        p = os.path.join(ROOT, "runs", f"ambig_{a.split}_{mode}", "results.jsonl")
        if os.path.exists(p):
            for l in open(p):
                x = json.loads(l)
                if x["id"] in rows:
                    rows[x["id"]][f"p_{mode}"] = x.get("probability")
                    rows[x["id"]][f"n_interp_{mode}"] = len(x.get("interpretations") or [])
    R = list(rows.values())
    rng = random.Random(0)
    table = []
    for subset in ["all", "agree", "conflict", "unsure"]:
        S = R if subset == "all" else [r for r in R if r["subset"] == subset]
        for key in ["vote_score", "p_text", "p_evidence"]:
            if any(r.get(key) is not None for r in S):
                table.append({"subset": subset, "detector": key, **metrics(S, key, rng)})
    # paired bootstrap of the AUC difference evidence - text on questions that have both
    both = [r for r in R if r.get("p_text") is not None and r.get("p_evidence") is not None]
    if both:
        diffs = []
        for _ in range(1000):
            s = [rng.choice(both) for _ in both]
            pe = [r["p_evidence"] for r in s if r["label"]], [r["p_evidence"] for r in s if not r["label"]]
            pt = [r["p_text"] for r in s if r["label"]], [r["p_text"] for r in s if not r["label"]]
            diffs.append(auc(*pe) - auc(*pt))
        diffs.sort()
        d = auc([r["p_evidence"] for r in both if r["label"]], [r["p_evidence"] for r in both if not r["label"]]) - \
            auc([r["p_text"] for r in both if r["label"]], [r["p_text"] for r in both if not r["label"]])
        print(f"AUC(evidence) - AUC(text) on {len(both)} questions: {d:+.3f} [{diffs[25]:+.3f}, {diffs[975]:+.3f}]")
    for t in table:
        print(f"{t['subset']:9s} {t['detector']:11s} n={t['n']:4d} AUC={t['auc']:.3f} [{t['auc_lo']:.3f},{t['auc_hi']:.3f}] "
              f"recall={t['recall']:.2f} fpr={t['fpr']:.2f} bal_acc={t['bal_acc']:.3f}")
    json.dump(table, open(os.path.join(ROOT, "runs", f"ambig_{a.split}_report.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run", "report"])
    ap.add_argument("--split", default="val200")
    ap.add_argument("--mode", default="evidence", choices=["text", "evidence"])
    ap.add_argument("--backend", default="deepseek-fc", help="agent config whose LLM settings to use")
    ap.add_argument("--max-cost", type=float, default=0.5)
    ap.add_argument("--concurrency", type=int, default=16)
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare()
    elif a.cmd == "run":
        asyncio.run(run(a))
    else:
        report(a)
