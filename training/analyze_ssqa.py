"""Behaviour analysis of dumped trajectories (trainer.rollout_data_dir / validation_data_dir).

Per dump file (= training step or validation round), measures the things the reward design could be gamed on:
  - search usage: searches per trajectory, share of trajectories that search the SAME query twice, empty-result rate
  - fallback: share answering "Cannot determine..." (still earns 0.5 format reward)
  - citations: share with any <cite>, share whose cited ids all exist in this trajectory's tool responses
  - format / length / turns
Accuracy is NOT recomputed here (needs the judge); it is read from the dump's `score` via the reward weights only
when --acc_from_score is set.

Usage: python analyze_ssqa.py rollouts/<RUN_NAME> [--every 5] [--show 2]
"""
import argparse
import glob
import json
import os
import re
import statistics as st

from search_reward import FALLBACK_TEXT, calculate_format_reward, calculate_search_reward, citation_stats

QUERY_RE = re.compile(r"<google_search>\s*(.*?)\s*</google_search>", re.DOTALL)
TOOL_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)


def analyze(rows):
    n = len(rows)
    s_num, dup, empty_tool, fallback, has_cite, cite_valid, fmt, chars, ans_chars = [], 0, 0, 0, 0, 0, 0, [], []
    tool_total = 0
    for r in rows:
        o = r["output"]
        queries = [" ".join(q.lower().split()) for q in QUERY_RE.findall(o)]
        s_num.append(calculate_search_reward(o)[1])
        dup += int(len(queries) != len(set(queries)))
        tools = TOOL_RE.findall(o)
        tool_total += len(tools)
        empty_tool += sum("</snippet>" not in t for t in tools)
        fallback += int(FALLBACK_TEXT in o)
        h, v = citation_stats(o)
        has_cite += h
        cite_valid += v
        fmt += calculate_format_reward(o) == 1.0
        chars.append(len(o))
        m = re.search(r"<answer>(.*?)</answer>", o, re.DOTALL)
        if m:
            ans_chars.append(len(re.split(r"<cite", m.group(1))[0].strip()))
    dist = {k: s_num.count(k) for k in sorted(set(s_num))}
    return {
        "n": n, "format_ok": fmt / n, "searches_mean": st.mean(s_num), "search_dist": dist,
        "dup_query": dup / n, "empty_tool_resp": empty_tool / max(tool_total, 1), "fallback": fallback / n,
        "has_cite": has_cite / n, "cite_valid": cite_valid / n, "chars_median": st.median(chars),
        "answer_chars_median": st.median(ans_chars) if ans_chars else 0, "score_mean": st.mean(r["score"] for r in rows),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump_dir")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.dump_dir, "*.jsonl")), key=lambda p: int(os.path.basename(p)[:-6]))
    print(f"{'step':>4} {'n':>4} {'score':>6} {'fmt':>5} {'srch':>5} {'dup_q':>6} {'empty':>6} {'fallbk':>6} "
          f"{'cite':>5} {'c_ok':>5} {'chars':>6} {'ans':>4}  searches/traj")
    last = None
    for f in files:
        step = int(os.path.basename(f)[:-6])
        if step % args.every and f != files[-1]:
            continue
        rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        a = analyze(rows)
        last = rows
        print(f"{step:>4} {a['n']:>4} {a['score_mean']:6.3f} {a['format_ok']:5.2f} {a['searches_mean']:5.2f} "
              f"{a['dup_query']:6.2f} {a['empty_tool_resp']:6.2f} {a['fallback']:6.2f} {a['has_cite']:5.2f} "
              f"{a['cite_valid']:5.2f} {a['chars_median']:6.0f} {a['answer_chars_median']:4.0f}  {a['search_dist']}")
    for r in (last or [])[: args.show]:
        print("=" * 90, f"\ngt={r['gts']!r} score={r['score']}\n{r['output'][-1200:]}")


if __name__ == "__main__":
    main()
