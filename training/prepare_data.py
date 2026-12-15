"""Build verl datasets for the search agent from the original SearchShortQA files.

Outputs (in --out_dir):
  train.parquet     5046 RL questions (original prompts, + data_source / reward_model / extra_info for verl)
  test_full.parquet 1012 eval questions rendered with the SAME system + user template as training
  val200.parquet    200-question stratified subset of test_full for in-training validation (cheaper)
  grader_template.txt  the author's SimpleQA-style judge prompt (A=correct / B=incorrect / C=not attempted)
"""
import argparse
import json
import os
import re

import pandas as pd

SRC_SETS = {  # eval question -> benchmark it came from (for stratified sampling / per-source metrics)
    "web_questions": ("web_questions.jsonl", "question"),
    "simple_qa": ("simple_qa.jsonl", "problem"),
    "chinese_simpleqa": ("chinese_simpleqa.jsonl", "question"),
}


def source_index(data_dir):
    idx = {}
    for name, (fn, key) in SRC_SETS.items():
        for line in open(f"{data_dir}/{fn}", encoding="utf-8"):
            q = json.loads(line)[key].strip()
            idx[q.lower()] = name
    return idx


def to_verl_row(i, query, answer, system, user_tmpl, source, split):
    return {
        "data_source": "search_qa",
        "agent_name": "tool_agent",
        "prompt": [{"role": "system", "content": system}, {"role": "user", "content": user_tmpl.replace("{query}", query)}],
        "reward_model": {"style": "model", "ground_truth": answer},
        "extra_info": {"index": i, "query": query, "answer": answer, "source": source, "split": split},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser("~/projects/SearchShortQA"))
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--val_size", type=int, default=200)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    data_dir = f"{args.src}/data"

    train = pd.read_parquet(f"{data_dir}/rl_train_data.parquet")
    system = train.iloc[0]["prompt"][0]["content"]
    user0, q0 = train.iloc[0]["prompt"][1]["content"], train.iloc[0]["query"]
    assert user0.count(q0) == 1
    user_tmpl = user0.replace(q0, "{query}")
    # every training prompt must be exactly this template - otherwise val would not match train
    for _, r in train.iterrows():
        assert r["prompt"][0]["content"] == system and r["prompt"][1]["content"] == user_tmpl.replace("{query}", r["query"])

    src_idx = source_index(data_dir)
    rows = [to_verl_row(i, r["query"], r["answer"], system, user_tmpl, src_idx.get(r["query"].strip().lower(), "other"), "train")
            for i, (_, r) in enumerate(train.iterrows())]
    pd.DataFrame(rows).to_parquet(f"{args.out_dir}/train.parquet")

    test = [json.loads(l) for l in open(f"{args.src}/eval/dataset/test_data.jsonl", encoding="utf-8")]
    train_q = set(train["query"].str.strip().str.lower())
    assert not any(t["query"].strip().lower() in train_q for t in test), "eval/train overlap"
    trows = [to_verl_row(i, t["query"], t["answer"], system, user_tmpl, src_idx.get(t["query"].strip().lower(), "other"), "test")
             for i, t in enumerate(test)]
    tdf = pd.DataFrame(trows)
    tdf.to_parquet(f"{args.out_dir}/test_full.parquet")

    # stratified subset: same source proportions as the full eval set, fixed seed
    src = tdf["extra_info"].map(lambda e: e["source"])
    frac = args.val_size / len(tdf)
    val = tdf.groupby(src, group_keys=False).apply(lambda g: g.sample(n=max(1, round(len(g) * frac)), random_state=0))
    val.to_parquet(f"{args.out_dir}/val{args.val_size}.parquet")

    acc_util = open(f"{args.src}/verl/verl/workers/reward_manager/utils/acc_util.py", encoding="utf-8").read()
    m = re.search(r'GRADER_en_TEMPLATE = """(.*?)""".strip\(\)', acc_util, re.DOTALL)
    open(f"{args.out_dir}/grader_template.txt", "w", encoding="utf-8").write(m.group(1).strip())

    print(f"train {len(rows)} | sources {pd.Series([r['extra_info']['source'] for r in rows]).value_counts().to_dict()}")
    print(f"test_full {len(tdf)} | sources {src.value_counts().to_dict()}")
    print(f"val{args.val_size} {len(val)} | sources {val['extra_info'].map(lambda e: e['source']).value_counts().to_dict()}")
    placeholders = re.findall(r"{(\w+)}", m.group(1))  # (no backslashes inside f-string expressions on py3.10)
    print(f"grader template {len(m.group(1))} chars; placeholders: {placeholders}")


if __name__ == "__main__":
    main()
