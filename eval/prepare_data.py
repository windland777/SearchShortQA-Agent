"""Build the evaluation sets from the SearchShortQA / IntentDisambigRL working directories.

  data/ssqa_test.jsonl      1012 SearchShortQA test questions (id, question, gold, source); none used in SFT/RL
  data/ssqa_test_300.ids    stratified 300-question subset (100 per source, seed 0) for paid backends
"""
import json
import os
import random

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SSQA = os.environ.get("SSQA_ROOT", os.path.join(ROOT, "training"))


def main() -> None:
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    d = pd.read_parquet(os.path.join(SSQA, "data/test_full.parquet"))
    rows = []
    for i, r in d.iterrows():
        e, rm = r["extra_info"], r["reward_model"]
        rows.append({"id": f"ssqa-{int(e['index'])}", "question": e["query"], "gold": rm["ground_truth"],
                     "source": e["source"]})
    with open(os.path.join(ROOT, "data/ssqa_test.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rng = random.Random(0)
    ids = []
    for s in sorted({r["source"] for r in rows}):
        pool = [r["id"] for r in rows if r["source"] == s]
        ids += rng.sample(pool, 100)
    open(os.path.join(ROOT, "data/ssqa_test_300.ids"), "w").write("\n".join(sorted(ids)) + "\n")
    print(len(rows), "test questions;", {s: sum(r["source"] == s for r in rows) for s in sorted({r["source"] for r in rows})})


if __name__ == "__main__":
    main()
