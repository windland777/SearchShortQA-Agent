"""Ask one question from the command line and print the trace.

  python -m agent.run --agent ssqa-sft "who wrote the novel Rebecca?"
  python -m agent.run --agent deepseek-fc --max-cost 0.05 "..."
"""
import argparse
import asyncio
import json

from agent.factory import build_agent, load_config
from agent.tools import MCPTools


def show(ev) -> None:
    d = ev.data
    if ev.kind == "llm":
        print(f"\n[llm turn {d.get('turn')}] {ev.latency:.2f}s  in={d.get('prompt_tokens')} out={d.get('completion_tokens')}")
        if d.get("reasoning"):
            print("  (reasoning) " + d["reasoning"][:400].replace("\n", " ") + " ...")
        print("  " + (d.get("text") or "").strip()[-1200:].replace("\n", "\n  "))
        for tc in d.get("tool_calls") or []:
            print(f"  -> tool call {tc['name']}({tc['arguments']})")
    elif ev.kind == "tool":
        err = f"  ERROR={d['error']}" if d.get("error") else ""
        print(f"\n[tool {d['name']}] {ev.latency:.2f}s attempts={d.get('attempts')}{err}  args={json.dumps(d.get('args'))}")
        print("  " + d.get("result", "")[:600].replace("\n", "\n  ") + " ...")
    elif ev.kind in ("final", "error"):
        print(f"\n[{ev.kind}] {json.dumps(d, ensure_ascii=False)}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--agent", default="ssqa-sft")
    ap.add_argument("--max-cost", type=float, default=0.05, help="CNY cap for paid APIs")
    a = ap.parse_args()
    cfg = load_config()
    async with MCPTools(cfg["defaults"]["mcp_url"], timeout=cfg["defaults"]["tool_timeout"]) as tools:
        agent = build_agent(a.agent, tools, cfg, max_cost_cny=a.max_cost)
        tr = await agent.run(a.question, on_event=show)
    print("\nsummary:", json.dumps(tr.summary()))


if __name__ == "__main__":
    asyncio.run(main())
