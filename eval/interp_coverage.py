"""How well do the detector's proposed readings cover AmbigQA's annotated interpretations? (free, rule-based)

  python -m eval.interp_coverage --split val200

For each truly ambiguous question (multipleQAs): gold = the annotated (question, answers) pairs. A gold interpretation
is covered if any of its answer aliases matches any answer the detector proposed (normalised containment either way).
Reported for the text-only and the evidence-based detector, on the same questions.
"""
import argparse
import json
import os
import re
import statistics as st
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = re.sub(r"\b(the|a|an)\b", " ", s)
    s = re.sub(r"[^\w]+", " ", s)
    return " ".join(s.split())


def match(gold: str, pred: str) -> bool:
    g, p = norm(gold), norm(pred)
    return bool(g) and bool(p) and (g in p or (len(p) >= 3 and p in g))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val200")
    a = ap.parse_args()
    rows = {r["id"]: r for r in map(json.loads, open(os.path.join(ROOT, "data", f"ambig_{a.split}.jsonl")))}
    det = {}
    for mode in ("text", "evidence"):
        p = os.path.join(ROOT, "runs", f"ambig_{a.split}_{mode}", "results.jsonl")
        det[mode] = {x["id"]: x for x in map(json.loads, open(p))} if os.path.exists(p) else {}
    amb = [r for r in rows.values() if r["label"] == 1 and r["pairs"] and all(r["id"] in det[m] for m in det)]
    print(f"{len(amb)} ambiguous questions with annotated interpretations")
    for mode in det:
        cov, n_int, any_cov = [], [], []
        for r in amb:
            preds = [str(i.get("answer", "")) for i in det[mode][r["id"]].get("interpretations") or []]
            hit = [any(match(g, p) for g in pair["answer"] for p in preds) for pair in r["pairs"]]
            cov.append(sum(hit) / len(hit))
            any_cov.append(any(hit))
            n_int.append(len(preds))
        print(f"  {mode:9s} gold interpretations covered {st.mean(cov):.3f} | >=1 covered {st.mean(any_cov):.3f} | "
              f"readings proposed {st.mean(n_int):.2f} (gold {st.mean(len(r['pairs']) for r in amb):.2f})")


if __name__ == "__main__":
    main()
