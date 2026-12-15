"""Compare runtime outputs and verl validation records for the same model.

  python -m eval.check_runtime runs/ssqa-sft_test eval-sft-1.7b-fixed
  python -m eval.check_runtime runs/ssqa-calib_test eval-lora-calib-s50

Matches questions by text against training/val_gen/<dump>/*.jsonl (the SearchShortQA final test dumps,
judged by the same DeepSeek grader) and reports: strict accuracy of both, paired McNemar, agreement of correctness,
byte-identical outputs, and mean searches.
"""
import glob
import json
import os
import statistics as st
import sys

from eval.compare import mcnemar


def q_of(inp: str) -> str:
    i = inp.find("**Question:**")
    return inp[i + 13:].split("For the given question")[0].strip()


def main() -> None:
    run, dump = sys.argv[1], sys.argv[2]
    mine = {r["question"]: r for r in map(json.loads, open(os.path.join(run, "scored.jsonl"), encoding="utf-8"))}
    ref = {}
    for l in open(glob.glob(os.path.join(os.environ.get("SSQA_ROOT", os.path.join(os.path.dirname(__file__), "..", "training")), "val_gen", dump, "*.jsonl"))[0]):
        r = json.loads(l)
        ref[q_of(r["input"])] = r
    qs = sorted(set(mine) & set(ref))
    a = [float(ref[q]["acc"]) == 1.0 for q in qs]
    b = [mine[q]["label"] == "correct" for q in qs]
    n10 = sum(x and not y for x, y in zip(a, b))
    n01 = sum(y and not x for x, y in zip(a, b))
    print(f"{run} vs verl dump {dump}: {len(qs)} questions")
    print(f"  accuracy  verl {sum(a) / len(qs):.3f}   ours {sum(b) / len(qs):.3f}   diff {(n01 - n10) / len(qs):+.3f} "
          f"(McNemar p={mcnemar(n10, n01):.3f}; {n10} only verl correct, {n01} only ours)")
    print(f"  same correctness on {sum(x == y for x, y in zip(a, b)) / len(qs):.1%} of questions; "
          f"byte-identical outputs {sum(ref[q]['output'].strip() == mine[q]['final_text'].strip() for q in qs)}")
    print(f"  searches  verl {st.mean(float(ref[q]['search_num']) for q in qs):.2f}   ours {st.mean(mine[q]['searches'] for q in qs):.2f}"
          f"   | fallback verl {st.mean(float(ref[q]['fallback_answer']) for q in qs):.3f}   ours "
          f"{st.mean('Cannot determine' in (mine[q]['final_text'] or '') for q in qs):.3f}")


if __name__ == "__main__":
    main()
