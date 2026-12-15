"""Re-judge a dumped evaluation (val_gen/<RUN_NAME>/<step>.jsonl) with the LLM judge, offline.

Reports, overall and per source benchmark:
  strict acc   = the training reward's notion (judge only if format == 1, else 0)
  lenient acc  = judge any <answer> text regardless of format (how much is lost to format alone)
  rule-vs-LLM agreement on the strictly judged answers (how noisy the cheap rule judge is)
Usage: JUDGE_MODE=llm python rescore_eval.py val_gen/<RUN_NAME>/0.jsonl
"""
import collections
import concurrent.futures
import json
import os
import sys

import pandas as pd

os.environ.setdefault("JUDGE_MODE", "llm")
import search_reward as R


def q_of(inp):
    i = inp.find("**Question:**")
    return inp[i + len("**Question:**"):].split("For the given question")[0].strip()


def main(path):
    R._init()
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    t = pd.read_parquet("data/test_full.parquet")
    src = {e["query"]: e["source"] for e in t["extra_info"]}
    items = []
    for r in rows:
        q = q_of(r["input"])
        items.append({"q": q, "gt": r["gts"], "pred": R.extract_pred(r["output"]),
                      "fmt": R.calculate_format_reward(r["output"]), "src": src.get(q, "?")})
    todo = [i for i, it in enumerate(items) if it["pred"]]
    llm = {}
    with concurrent.futures.ThreadPoolExecutor(32) as ex:
        futs = {ex.submit(R.llm_judge, items[i]["q"], items[i]["gt"], items[i]["pred"]): i for i in todo}
        for f in concurrent.futures.as_completed(futs):
            llm[futs[f]] = f.result()
    fails = sum(v is None for v in llm.values())

    stats = collections.defaultdict(collections.Counter)
    agree = collections.Counter()
    for i, it in enumerate(items):
        v = llm.get(i)
        for key in (it["src"], "ALL"):
            s = stats[key]
            s["n"] += 1
            s["lenient"] += v == "A"
            s["strict"] += (v == "A") and it["fmt"] == 1.0
            s["not_attempted"] += v == "C"
        if it["fmt"] == 1.0 and it["pred"] and v:
            rv = R.rule_judge(it["q"], it["gt"], it["pred"])
            agree[(rv == "A", v == "A")] += 1
    print(f"{path}: {len(rows)} rows, judged {len(todo)}, judge failures {fails}")
    for k in sorted(stats, key=lambda x: (x == "ALL", x)):
        s = stats[k]
        print(f"  {k:17s} n={s['n']:4d}  strict acc {s['strict']/s['n']:.3f}  lenient acc {s['lenient']/s['n']:.3f}  "
              f"not-attempted {s['not_attempted']/s['n']:.3f}")
    n = sum(agree.values())
    print(f"  rule vs LLM on {n} well-formed answers: both correct {agree[(True, True)]}, both wrong {agree[(False, False)]}, "
          f"rule-only correct {agree[(True, False)]}, LLM-only correct {agree[(False, True)]}  -> agreement "
          f"{(agree[(True, True)] + agree[(False, False)]) / max(n, 1):.1%}")
    u = R.USAGE
    print(f"  judge usage: {u}  (prompt cache hit rate {u['prompt_cached'] / max(u['prompt'], 1):.0%})")


if __name__ == "__main__":
    main(sys.argv[1])
