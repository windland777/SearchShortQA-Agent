"""Check reward ordering and the saved full-test metrics without a model or API."""
from training.search_reward_v2 import combine, base
from agent.answer import tag_format_ok

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))



def main():
    trace = ("<think>search</think><google_search>test</google_search>user"
             "<tool_response><snippet>fact</snippet></tool_response><answer>fact</answer>")
    for response, target in [(trace, 1), (trace.replace("fact", base.FALLBACK_TEXT), 0.5),
                             (trace[:-1], 0), ("<answer>guess</answer>", 0)]:
        assert tag_format_ok(response) == base.calculate_format_reward(response) == target
    assert base.calculate_search_reward(trace) == (0.2, 1)
    assert base.calculate_search_reward(trace * 7) == (1.0, 7)
    for fmt, verdict, fallback, expected in [
        (0, "A", False, 0), (1, "B", False, 0.3),
        (0.5, None, True, 0.4), (1, "C", False, 0.4), (1, "A", False, 1)
    ]:
        assert combine("calib", fmt, verdict, 0, fallback) == expected
        assert combine("calib", fmt, verdict, 1, fallback) == expected
    selected = {r["run"]: r for r in rows("metrics/test_full.csv") if r["source"] == "ALL"}
    for name in ("sft", "orig", "nosearch", "drgrpo", "calib"):
        row = selected[name]
        assert int(row["n"]) == 1012
        precision = float(row["acc"]) / (1 - float(row["abstain"]))
        assert abs(precision - float(row["precision"])) < 1e-8
        print(f"{name:<10} precision {precision:.1%}   abstention {float(row['abstain']):.1%}")
    assert round(float(selected["calib"]["precision"]), 3) == 0.693


if __name__ == "__main__":
    main()
