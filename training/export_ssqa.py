"""Export every SearchShortQA run into CSVs (figures are drawn separately by plot_ssqa.py).

Usage (from training/):  python export_ssqa.py <out_dir>
  reads  <run>.log (per-step trainer metrics), rollouts/<run>/<step>.jsonl (train dumps, score only),
         val_gen/<run>/<step>.jsonl (val200, greedy), val_gen/eval-*/0.jsonl (full test 1012, greedy)
  writes <out_dir>/{train_by_step,train_groups,val_by_step,test_full,paired}.csv

One yardstick for all runs, independent of the reward each run was trained on:
  correct  = judge verdict A and format ok           abstain = "Cannot determine..." fallback or verdict C
  fmtfail  = format reward < 0.5                      wrong   = everything else (a confident wrong answer)
  precision = correct / (1 - abstain)                 F = harmonic mean(acc, precision)   (SimpleQA metrics)
  hit = some gold-answer alias appears in the trajectory's tool responses (retrieval succeeded)
"""
import collections as C
import glob
import json
import math
import os
import re
import statistics as st
import sys
import unicodedata

import pandas as pd

RUNS = {"rl-orig-1.7b": "orig", "rl-nosearch-1.7b": "nosearch", "rl-calib-1.7b": "calib", "rl-drgrpo-1.7b": "drgrpo"}
# Full-test evals. RL policies are evaluated as they ran in training: SFT base + UNMERGED LoRA (run_eval_lora.sh).
# baseline@50 cannot be evaluated: trainer.max_actor_ckpt_to_keep=2 deleted its actor weights (kept 75/100).
EVALS = {"eval-sft-1.7b-fixed": ("sft", 0), "eval-lora-orig-s100": ("orig", 100),
         "eval-lora-nosearch-s50": ("nosearch", 50), "eval-lora-calib-s50": ("calib", 50),
         "eval-lora-drgrpo-s50": ("drgrpo", 50)}
# The same checkpoints merged into bf16 weights (merge_rl_adapter.py) -- kept only to document the merge pitfall:
# bf16 rounding drops 74-89% of the LoRA update, so these are heavily attenuated policies.
MERGED = {"eval-rl-orig-s100": ("orig", 100), "eval-rl-nosearch-s50": ("nosearch", 50),
          "eval-rl-calib-s50": ("calib", 50), "eval-rl-drgrpo-s50": ("drgrpo", 50)}
TRAIN_KEYS = {"acc/mean": "acc", "format/mean": "format", "search_num/mean": "searches", "fallback_answer/mean": "fallback",
              "not_attempted/mean": "not_attempted", "has_cite/mean": "has_cite", "cite_valid/mean": "cite_valid",
              "score/mean": "score", "response_length/mean": "resp_tokens", "num_turns/mean": "turns",
              "actor/entropy": "entropy", "actor/kl_loss": "kl", "actor/grad_norm": "grad_norm",
              "actor/pg_clipfrac": "clipfrac", "timing_s/step": "sec_step", "timing_s/gen": "sec_gen",
              "perf/max_memory_allocated_gb": "gpu_gb"}
TOOL_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.S)
GROUP = 8


def norm(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(s)).lower())


def aliases(g):
    parts = re.split(r"[（）()/、,，;；]|\bor\b", norm(g))
    out = {p.strip(" .'\"") for p in parts} | {norm(g).strip()}
    return [a for a in out if len(a) >= 2]


def hit(r):
    tools = norm(" ".join(TOOL_RE.findall(r["output"])))
    return any(a in tools for a in aliases(r["gts"]))


def lab(r):
    if float(r["acc"]) == 1:
        return "correct"
    if float(r["fallback_answer"]) == 1 or float(r["not_attempted"]) == 1:
        return "abstain"
    return "fmtfail" if float(r["format"]) < 0.5 else "wrong"


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(b, c):  # exact two-sided binomial test on the discordant pairs
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def summary(R):
    """Yardstick metrics of a list of judged trajectories (val or test dump)."""
    n = len(R)
    L = C.Counter(lab(r) for r in R)
    acc, ab = L["correct"] / n, L["abstain"] / n
    prec = acc / max(1e-9, 1 - ab)
    lo, hi = wilson(L["correct"], n)
    s = [int(float(r["search_num"])) for r in R]
    H = [hit(r) for r in R]
    ah = [float(r["acc"]) for r, h in zip(R, H) if h]
    am = [float(r["acc"]) for r, h in zip(R, H) if not h]
    return {"n": n, "acc": acc, "acc_lo": lo, "acc_hi": hi, "abstain": ab, "wrong": L["wrong"] / n,
            "fmtfail": L["fmtfail"] / n, "precision": prec, "F": 2 * acc * prec / max(1e-9, acc + prec),
            "searches": st.mean(s), **{f"share_{k}search": s.count(k) / n for k in range(1, 6)},
            "chars": st.mean(len(r["output"]) for r in R), "has_cite": st.mean(float(r["has_cite"]) for r in R),
            "cite_valid": st.mean(float(r["cite_valid"]) for r in R), "hit": st.mean(H),
            "acc_hit": st.mean(ah) if ah else float("nan"), "acc_miss": st.mean(am) if am else float("nan"),
            "score_own_reward": st.mean(float(r["score"]) for r in R),
            # the ORIGINAL reward 0.6*acc + 0.3*format + 0.1*search (search counts only if format == 1), by component
            "orig_c_acc": 0.6 * st.mean(float(r["acc"]) for r in R),
            "orig_c_format": 0.3 * st.mean(float(r["format"]) for r in R),
            "orig_c_search": 0.1 * st.mean(float(r["search_reward"]) * (float(r["format"]) == 1.0) for r in R)}


def train_by_step(run):
    """Trainer step lines; a step logged twice (resumed / relaunched run) keeps its last occurrence."""
    rows = {}
    for line in open(f"{run}.log", encoding="utf-8", errors="replace"):
        m = re.search(r"step:(\d+) - (.*)", line)
        if not m:
            continue
        kv = dict(p.split(":", 1) for p in m.group(2).split(" - ") if ":" in p)
        row = {"run": RUNS[run], "step": int(m.group(1))}
        for k, name in TRAIN_KEYS.items():
            if k in kv:
                row[name] = float(kv[k])
        rows[row["step"]] = row
    return [rows[s] for s in sorted(rows)]


def train_groups(run):
    """GRPO group structure per training step from the dumps (the n samples of a prompt are contiguous).
    correct <=> score >= 0.85 under every reward variant (orig .92-1.0, nosearch .9, calib 1.0; wrong <= .4)."""
    rows = []
    for f in sorted(glob.glob(f"rollouts/{run}/*.jsonl"), key=lambda p: int(os.path.basename(p)[:-6])):
        R = load(f)
        if len(R) % GROUP:
            continue
        G = [R[i:i + GROUP] for i in range(0, len(R), GROUP)]
        corr = [[r["score"] >= 0.85 for r in g] for g in G]
        rows.append({"run": RUNS[run], "step": int(os.path.basename(f)[:-6]), "groups": len(G),
                     "zero_std": st.mean(len({round(r["score"], 6) for r in g}) == 1 for g in G),
                     "all_correct": st.mean(all(c) for c in corr), "none_correct": st.mean(not any(c) for c in corr),
                     "mixed": st.mean(any(c) and not all(c) for c in corr),
                     # all-correct groups whose scores still differ: only the search term can make them differ
                     "all_correct_nonzero_std": st.mean(all(c) and len({round(r["score"], 6) for r in g}) > 1
                                                        for g, c in zip(G, corr))})
    return rows


def example_group(run="rl-orig-1.7b", steps=range(26, 51)):
    """A real all-correct GRPO group from the baseline where only the search term differs: per-trajectory advantage
    with verl's std normalization (torch.std, unbiased) vs without. Under the orig reward a correct, well-formatted
    trajectory scores 0.9 + 0.1*min(n/5, 1) = 0.9 + 0.02n  ->  n = (score - 0.9) / 0.02."""
    best = None
    for s in steps:
        R = load(f"rollouts/{run}/{s}.jsonl")
        for gi in range(0, len(R), GROUP):
            sc = [r["score"] for r in R[gi:gi + GROUP]]
            if min(sc) < 0.85 or len({round(x, 6) for x in sc}) != 2:
                continue
            n = [round((x - 0.9) / 0.02) for x in sc]
            key = (n.count(1), s)  # most 1-search trajectories = the habit the update is pushing against
            if best is None or key > best[0]:
                best = (key, s, gi, sc, n)
    _, s, gi, sc, n = best
    mu = st.mean(sc)
    sd = st.stdev(sc)
    return [{"step": s, "group_start": gi, "traj": i + 1, "searches": k, "score": x, "adv_raw": x - mu,
             "adv_std_norm": (x - mu) / (sd + 1e-6)} for i, (x, k) in enumerate(sorted(zip(sc, n)))]


def retest_row(name, step, a, b):
    """Same model, same 200 questions, evaluated twice (in-training validation vs the later full-test run).
    For the SFT model the weights are bit-identical (step 0 = SFT + LoRA with B=0), so every flip is evaluation
    noise: vLLM batch-dependent numerics under greedy decoding, live search results for queries not in the cache."""
    A = {r["input"]: r for r in a}
    B = {r["input"]: r for r in b}
    keys = [k for k in A if k in B]
    la, lb = [lab(A[k]) for k in keys], [lab(B[k]) for k in keys]
    ca, cb = [x == "correct" for x in la], [x == "correct" for x in lb]
    return {"run": name, "step": step, "n": len(keys), "acc_in_training": st.mean(ca), "acc_retest": st.mean(cb),
            "same_output_text": st.mean(A[k]["output"] == B[k]["output"] for k in keys),
            "same_label": st.mean(x == y for x, y in zip(la, lb)),
            "correct_flips": sum(x != y for x, y in zip(ca, cb))}


def bootstrap_rows(split, name, step, ref, cur, B=2000, seed=0):
    """Paired bootstrap over questions: 95% CI of (model - SFT) for every yardstick metric."""
    import random
    rm = {r["input"]: lab(r) for r in ref}
    cm = {r["input"]: lab(r) for r in cur}
    keys = [k for k in rm if k in cm]
    pairs = [(rm[k], cm[k]) for k in keys]

    def metrics(P, side):
        n = len(P)
        L = C.Counter(p[side] for p in P)
        acc, ab = L["correct"] / n, L["abstain"] / n
        prec = acc / max(1e-9, 1 - ab)
        return {"acc": acc, "abstain": ab, "wrong": L["wrong"] / n, "precision": prec,
                "F": 2 * acc * prec / max(1e-9, acc + prec)}

    def delta(P):
        m0, m1 = metrics(P, 0), metrics(P, 1)
        return {k: m1[k] - m0[k] for k in m0}

    point = delta(pairs)
    rng = random.Random(seed)
    boots = [delta([pairs[rng.randrange(len(pairs))] for _ in pairs]) for _ in range(B)]
    rows = []
    for k, v in point.items():
        s = sorted(b[k] for b in boots)
        rows.append({"split": split, "run": name, "step": step, "metric": k, "delta_vs_sft": v,
                     "ci_lo": s[int(0.025 * B)], "ci_hi": s[int(0.975 * B) - 1],
                     "significant": not (s[int(0.025 * B)] <= 0 <= s[int(0.975 * B) - 1])})
    # exact McNemar on the "confident wrong" indicator as well (hallucination rate)
    lost = sum(a != "wrong" and b == "wrong" for a, b in pairs)
    gain = sum(a == "wrong" and b != "wrong" for a, b in pairs)
    rows.append({"split": split, "run": name, "step": step, "metric": "wrong_mcnemar_p", "delta_vs_sft": (lost - gain) / len(pairs),
                 "ci_lo": float("nan"), "ci_hi": float("nan"), "significant": mcnemar(lost, gain) < 0.05,
                 "p": mcnemar(lost, gain)})
    return rows


def paired_row(split, name, ref, cur, step):
    ref_m = {r["input"]: lab(r) for r in ref}
    cur_m = {r["input"]: lab(r) for r in cur}
    keys = [k for k in ref_m if k in cur_m]
    lost = sum(ref_m[k] == "correct" and cur_m[k] != "correct" for k in keys)
    gain = sum(ref_m[k] != "correct" and cur_m[k] == "correct" for k in keys)
    T = C.Counter((ref_m[k], cur_m[k]) for k in keys)
    return {"split": split, "run": name, "step": step, "n": len(keys), "lost_correct": lost, "gained_correct": gain,
            "net": (gain - lost) / len(keys), "mcnemar_p": mcnemar(lost, gain),
            "abstain_to_wrong": T[("abstain", "wrong")], "correct_to_abstain": T[("correct", "abstain")],
            "correct_to_wrong": T[("correct", "wrong")], "wrong_to_abstain": T[("wrong", "abstain")]}


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    pd.DataFrame([r for run in RUNS for r in train_by_step(run)]).to_csv(f"{out}/train_by_step.csv", index=False)
    pd.DataFrame([r for run in RUNS for r in train_groups(run)]).to_csv(f"{out}/train_groups.csv", index=False)
    pd.DataFrame(example_group()).to_csv(f"{out}/example_group.csv", index=False)

    sft_val = load("val_gen/rl-orig-1.7b/0.jsonl")  # step 0 of the baseline = the SFT model, greedy -> shared by all runs
    val, paired = [{"run": "sft", "step": 0, **summary(sft_val)}], []
    for run, name in RUNS.items():
        for f in sorted(glob.glob(f"val_gen/{run}/*.jsonl"), key=lambda p: int(os.path.basename(p)[:-6])):
            step = int(os.path.basename(f)[:-6])
            if step == 0:
                continue
            R = load(f)
            val.append({"run": name, "step": step, **summary(R)})
            paired.append(paired_row("val200", name, sft_val, R, step))
    pd.DataFrame(val).to_csv(f"{out}/val_by_step.csv", index=False)

    src = {e["query"]: e.get("source", "?") for e in pd.read_parquet("data/test_full.parquet")["extra_info"]}
    val_q = {e["query"] for e in pd.read_parquet("data/val200.parquet")["extra_info"]}
    print(f"val200 questions inside test_full: {len(val_q & set(src))}/{len(val_q)}")

    def q_of(inp):
        i = inp.find("**Question:**")
        return inp[i + 13:].split("For the given question")[0].strip()

    def eval_dump(d):
        fs = glob.glob(f"val_gen/{d}/*.jsonl")
        return load(fs[0]) if fs else None

    test, sft_test, sft_held, retest, boot, merged = [], None, None, [], [], []
    for d, (name, step) in EVALS.items():
        R = eval_dump(d)
        if R is None:
            print("missing", d)
            continue
        miss = sum(q_of(r["input"]) not in src for r in R)
        assert miss == 0, f"{d}: {miss} questions not matched to a source"
        by = C.defaultdict(list)
        for r in R:
            by[src[q_of(r["input"])]].append(r)
        # val200 is a subset of the test set and the reward variants were designed while watching the baseline on
        # val200 -> also report the 812 questions never looked at during the study ("heldout812")
        held = [r for r in R if q_of(r["input"]) not in val_q]
        test.append({"run": name, "step": step, "source": "ALL", **summary(R)})
        test.append({"run": name, "step": step, "source": "heldout812", **summary(held)})
        test += [{"run": name, "step": step, "source": s, **summary(by[s])} for s in sorted(by)]
        run_dir = {v: k for k, v in RUNS.items()}.get(name, "rl-orig-1.7b")
        in_training = f"val_gen/{run_dir}/{step}.jsonl"
        if os.path.exists(in_training):
            retest.append({"eval": "sft" if name == "sft" else "unmerged LoRA",
                           **retest_row(name, step, load(in_training), R)})
        if name == "sft":
            sft_test, sft_held = R, held
        elif sft_test is not None:
            paired.append(paired_row("test1012", name, sft_test, R, step))
            paired.append(paired_row("heldout812", name, sft_held, held, step))
            boot += bootstrap_rows("test1012", name, step, sft_test, R)
            boot += bootstrap_rows("heldout812", name, step, sft_held, held)
    for d, (name, step) in MERGED.items():
        R = eval_dump(d)
        if R is None:
            continue
        merged.append({"run": name, "step": step, "eval": "merged bf16", **summary(R)})
        run_dir = {v: k for k, v in RUNS.items()}[name]
        in_training = f"val_gen/{run_dir}/{step}.jsonl"
        retest.append({"eval": "merged bf16", **retest_row(name, step, load(in_training), R)})
    pd.DataFrame(merged).to_csv(f"{out}/test_full_merged_bf16.csv", index=False)
    pd.DataFrame(test).to_csv(f"{out}/test_full.csv", index=False)
    pd.DataFrame(paired).to_csv(f"{out}/paired.csv", index=False)
    pd.DataFrame(retest).to_csv(f"{out}/retest.csv", index=False)
    pd.DataFrame(boot).to_csv(f"{out}/bootstrap_vs_sft.csv", index=False)
    for f in sorted(os.listdir(out)):
        print(f, len(pd.read_csv(f"{out}/{f}")), "rows")


if __name__ == "__main__":
    main()
