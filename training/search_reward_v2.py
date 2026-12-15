"""Reward variants for the SearchShortQA reward-design study. Parsing / format / judge are shared with
search_reward.py. Each variant combines these components with a different policy.

Select with the hydra override  +custom_reward_function.reward_kwargs.variant=<name>

  orig      0.6*acc + 0.3*format + 0.1*search              identical to search_reward.py (sanity check)
  nosearch  0.6*acc + 0.3*format                           drop the search-count bonus
  calib     format fail 0 | wrong `wrong` | abstain `abstain` | correct 1.0
            abstain = the "Cannot determine ..." fallback or a judge verdict C (not attempted)
            defaults wrong=0.3, abstain=0.4 -> attempting pays off iff P(correct) > (abstain-wrong)/(1-wrong) = 0.14

Why `nosearch` (diagnosis of the orig-reward baseline rl-orig-1.7b, steps 26-51):
  In groups where all 8 rollouts are correct (21% of groups) the scores differ ONLY by the search term
  (0.92 / 0.94 / 0.96 ...). GRPO divides by the group std, so these 0.02 gaps become advantages of
  -0.59 (1 search) vs +1.08 (2 searches) -- as large as the correct-vs-wrong signal in mixed groups.
  The policy learns "search once more"; at the 5-search cap the SFT habit is to answer "Cannot determine",
  so the fallback rate rose .155 -> .240 and val accuracy fell .495 -> .450 by step 50.
  With the search term removed, all-correct groups have zero variance and contribute no gradient.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search_reward as base  # noqa: E402

VARIANTS = ("orig", "nosearch", "calib")


def combine(variant, fmt, verdict, search_r, fallback, wrong=0.3, abstain=0.4):
    """Score of one trajectory. fmt in {0, 0.5, 1}; verdict in {"A","B","C",None}; fallback bool."""
    acc = 1.0 if (fmt == 1.0 and verdict == "A") else 0.0
    if variant == "orig":
        return base.W_ACC * acc + base.W_FORMAT * fmt + base.W_SEARCH * (search_r if fmt == 1.0 else 0.0)
    if variant == "nosearch":
        return base.W_ACC * acc + base.W_FORMAT * fmt
    if variant == "calib":
        if fmt == 0.0:
            return 0.0
        if fallback or verdict == "C":
            return abstain
        return 1.0 if acc else wrong
    raise ValueError(f"unknown reward variant {variant!r}, expected one of {VARIANTS}")


def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos, variant="nosearch",
                        wrong=0.3, abstain=0.4, **kwargs):
    out = base.compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos, **kwargs)
    if variant == "orig":
        return out
    for i, d in enumerate(out):
        # recover the verdict from the base outputs: acc=1 -> A, not_attempted -> C, judged otherwise -> B
        verdict = "A" if d["acc"] == 1.0 else "C" if d["not_attempted"] == 1.0 else "B"
        d["score"] = combine(variant, d["format"], verdict, d["search_reward"], d["fallback_answer"] == 1.0,
                             wrong=wrong, abstain=abstain)
    return out
