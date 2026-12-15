"""Convert the author's SFT trajectories into verl multi-turn SFT data.

Source: data/sft_train_filter_data.jsonl (3248 rows: query, answer, response, full_response, pred).
`full_response` is one string:  <think>..</think> <google_search>q</google_search> <tool_response>snippets</tool_response>
                                <think>..</think> ... <answer>..<cite ..>..</cite></answer>
It is split into the same message structure the RL agent loop produces, so SFT and RL see identical formats:
    system, user, assistant(think+search), tool(snippets), assistant(think+search), tool, ..., assistant(think+answer)
verl's MultiTurnSFTDataset puts loss only on assistant turns -> tool responses are excluded from the loss
(the author used a modified LlamaFactory with `mask_span_types: tool_response` for the same purpose).

Samples that do not parse cleanly or exceed --max_tokens are dropped (truncating would teach unfinished answers).
"""
import argparse
import json
import os
import random
import re

import pandas as pd
from transformers import AutoTokenizer

TOOL_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)


def split_trajectory(full):
    """Return [(role, content), ...] or None if the trajectory does not follow the expected grammar."""
    msgs, pos = [], 0
    for m in TOOL_RE.finditer(full):
        seg = full[pos:m.start()].strip()
        if not seg.endswith("</google_search>"):
            return None
        msgs += [("assistant", seg), ("tool", m.group(1))]
        pos = m.end()
    final = full[pos:].strip()
    if not msgs or not final.endswith("</answer>") or "<answer>" not in final:
        return None
    msgs.append(("assistant", final))
    # Qwen3's chat template keeps only ONE <think> block per assistant message (reasoning before the last
    # </think> is collapsed) -> require at most one think per assistant turn to keep the text lossless.
    if any(r == "assistant" and c.count("<think>") > 1 for r, c in msgs):
        return None
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser("~/projects/SearchShortQA/data/sft_train_filter_data.jsonl"))
    ap.add_argument("--rl_train", default="data/train.parquet", help="to reuse the exact RL system/user prompt")
    ap.add_argument("--model", default=os.path.expanduser("~/models/Qwen3-1.7B"))
    ap.add_argument("--max_tokens", type=int, default=6144)
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--out_dir", default="data")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    rl = pd.read_parquet(args.rl_train)
    system = rl.iloc[0]["prompt"][0]["content"]
    user_tmpl = rl.iloc[0]["prompt"][1]["content"].replace(rl.iloc[0]["extra_info"]["query"], "{query}")
    rl_q = set(rl["extra_info"].map(lambda e: e["query"].strip().lower()))

    rows, drop = [], {"parse": 0, "too_long": 0, "in_rl_train": 0}
    lengths = []
    for line in open(args.src, encoding="utf-8"):
        d = json.loads(line)
        if d["query"].strip().lower() in rl_q:
            drop["in_rl_train"] += 1
            continue
        parts = split_trajectory(d["full_response"])
        if parts is None:
            drop["parse"] += 1
            continue
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user_tmpl.replace("{query}", d["query"])}]
        messages += [{"role": r, "content": c} for r, c in parts]
        n_tok = len(tok.apply_chat_template(messages, tokenize=True))
        if n_tok > args.max_tokens:
            drop["too_long"] += 1
            continue
        lengths.append(n_tok)
        rows.append({"messages": messages, "enable_thinking": True, "query": d["query"], "answer": d["answer"],
                     "n_search": sum(m["role"] == "tool" for m in messages)})

    random.Random(0).shuffle(rows)
    n_val = max(1, int(len(rows) * args.val_frac))
    pd.DataFrame(rows[n_val:]).to_parquet(f"{args.out_dir}/sft_train.parquet")
    pd.DataFrame(rows[:n_val]).to_parquet(f"{args.out_dir}/sft_val.parquet")

    lengths.sort()
    print(f"kept {len(rows)} (train {len(rows) - n_val}, val {n_val}); dropped {drop}")
    print(f"tokens: median {lengths[len(lengths) // 2]}, p90 {lengths[int(len(lengths) * .9)]}, max {lengths[-1]}")
    print("searches per sample:", pd.Series([r["n_search"] for r in rows]).value_counts().sort_index().to_dict())
    # show how the first sample renders, so we can eyeball that tool turns look like the RL agent loop's
    text = tok.apply_chat_template(rows[0]["messages"], tokenize=False)
    i = text.find("<tool_response>")
    print("render around first tool turn:\n", text[i - 200:i + 150])


if __name__ == "__main__":
    main()
