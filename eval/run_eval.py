"""Run an agent on a dataset; one JSON line per question (answer, final text, trace summary and events).

  python -m eval.run_eval --agent ssqa-sft --data data/ssqa_test.jsonl --out runs/ssqa-sft_test --concurrency 32
  python -m eval.run_eval --agent deepseek-fc --data data/ssqa_test.jsonl --ids data/ssqa_test_300.ids \
         --out runs/deepseek-fc_test300 --max-cost 3.0
Resumable: ids already present in <out>/results.jsonl are skipped. Paid backends need --max-cost (hard cap, CNY).
Score afterwards with: python -m eval.score <out>
"""
import argparse
import asyncio
import json
import os
import time

from agent.factory import build_agent, load_config
from agent.llm import BudgetExceeded
from agent.tools import MCPTools


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", help="file with one id per line: run only these")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--mcp-url")
    ap.add_argument("--tool-timeout", type=float)
    ap.add_argument("--tool-retries", type=int)
    ap.add_argument("--max-cost", type=float, help="CNY cap on the agent's LLM calls (required for paid APIs)")
    ap.add_argument("--keep-events", action="store_true", default=True)
    a = ap.parse_args()

    cfg = load_config()
    acfg = cfg["agents"][a.agent]
    if acfg.get("price") and a.max_cost is None:
        raise SystemExit(f"{a.agent} is a paid API: pass --max-cost")
    rows = load_jsonl(a.data)
    if a.ids:
        keep = {l.strip() for l in open(a.ids) if l.strip()}
        rows = [r for r in rows if str(r["id"]) in keep]
    if a.limit:
        rows = rows[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "results.jsonl")
    done = {str(json.loads(l)["id"]) for l in open(path)} if os.path.exists(path) else set()
    todo = [r for r in rows if str(r["id"]) not in done]
    d = cfg["defaults"]
    meta = {"agent": a.agent, "data": a.data, "n": len(rows), "mcp_url": a.mcp_url or d["mcp_url"],
            "tool_timeout": a.tool_timeout or d["tool_timeout"],
            "tool_retries": d["tool_retries"] if a.tool_retries is None else a.tool_retries,
            "concurrency": a.concurrency, "started": time.strftime("%F %T")}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(f"{a.agent}: {len(rows)} questions, {len(done)} done, {len(todo)} to run", flush=True)

    lock, t_start, n_done, stop = asyncio.Lock(), time.time(), 0, False
    async with MCPTools(meta["mcp_url"], timeout=meta["tool_timeout"], retries=meta["tool_retries"]) as tools:
        agent = build_agent(a.agent, tools, cfg, max_cost_cny=a.max_cost)
        sem = asyncio.Semaphore(a.concurrency)

        async def one(row: dict) -> None:
            nonlocal n_done, stop
            if stop:
                return
            async with sem:
                if stop:
                    return
                tr = await agent.run(row["question"])
            if any(e.kind == "error" and "BudgetExceeded" in e.data.get("error", "") for e in tr.events):
                stop = True          # do not write a truncated record; the run can be resumed with a higher cap
                return
            rec = {**row, "agent": a.agent, "answer": tr.answer, "final_text": tr.final_text, **tr.summary()}
            if a.keep_events:
                rec["events"] = tr.to_dict()["events"]
            async with lock:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_done += 1
                if n_done % 50 == 0 or n_done == len(todo):
                    el = time.time() - t_start
                    print(f"  {n_done}/{len(todo)}  {el / 60:.1f} min  {n_done / el:.2f} q/s  "
                          f"llm cost CNY {agent.llm.total.cost_cny:.3f}", flush=True)

        try:
            await asyncio.gather(*[one(r) for r in todo])
        except BudgetExceeded as e:
            print("stopped:", e)
    if stop:
        print(f"STOPPED at the cost cap (CNY {a.max_cost}); {n_done} written. Resume with a higher --max-cost.")
    print(f"done in {(time.time() - t_start) / 60:.1f} min; agent LLM usage: {agent.llm.total}")


if __name__ == "__main__":
    asyncio.run(main())
