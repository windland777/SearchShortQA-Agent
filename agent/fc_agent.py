"""Tool calling through the chat completions API.

Works with backends supporting the `tools` parameter, including the DeepSeek API and local vLLM servers (use
`--enable-auto-tool-choice --tool-call-parser hermes`). The tool schemas come from the MCP server's tool list, so adding
a tool to the server makes it available here without code changes.

Loop: chat -> execute the requested tool calls (in parallel, up to max_parallel per turn) -> append role=tool messages
-> repeat until the model answers without calling a tool. Budgets: max_tool_calls in total (afterwards tool_choice=
"none" forces an answer) and max_turns LLM calls. Invalid tool arguments are returned to the model as an error message
instead of crashing the run.
"""
import asyncio
import json
import time

from agent.answer import extract_answer
from agent.llm import LLM
from agent.trace import Trace


class FCAgent:
    protocol = "fc"

    def __init__(self, name: str, llm: LLM, tools, system_prompt: str, user_template: str,
                 tool_names: tuple[str, ...] = ("web_search",), max_turns: int = 8, max_tool_calls: int = 5,
                 max_parallel: int = 3, max_tool_chars: int = 4000, temperature: float = 0.0,
                 max_tokens: int | None = 2048, top_k: int = 5, require_first_tool: bool = False):
        self.name, self.llm, self.tools = name, llm, tools
        # Force a search before the model's first turn. Done by the runtime (a synthetic web_search(question) call +
        # its result in the history), not with tool_choice="required": in vLLM 0.10 "required" + the Qwen3 reasoning
        # parser fails with HTTP 400 ("Invalid JSON: EOF while parsing") on most requests.
        self.require_first_tool = require_first_tool
        self.system_prompt, self.user_template = system_prompt, user_template
        self.tool_names = list(tool_names)
        self.max_turns, self.max_tool_calls, self.max_parallel = max_turns, max_tool_calls, max_parallel
        self.max_tool_chars, self.temperature, self.max_tokens, self.top_k = max_tool_chars, temperature, max_tokens, top_k

    def messages(self, question: str) -> list[dict]:
        return [{"role": "system", "content": self.system_prompt},
                {"role": "user", "content": self.user_template.replace("{question}", question)}]

    async def _exec(self, tc) -> tuple[dict, object, float]:
        t0 = time.time()
        try:
            args = json.loads(tc.function.arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except Exception as e:
            from agent.tools import ToolResult
            return {}, ToolResult(f"Invalid arguments for {tc.function.name}: {e}", "bad_arguments", 0, 0.0), t0
        if tc.function.name not in self.tool_names:
            from agent.tools import ToolResult
            return args, ToolResult(f"Unknown tool {tc.function.name}. Available: {self.tool_names}", "unknown_tool", 0,
                                    0.0), t0
        if tc.function.name == "web_search":
            args.setdefault("top_k", self.top_k)
        return args, await self.tools.call(tc.function.name, args), t0

    async def run(self, question: str, on_event=None, messages: list[dict] | None = None) -> Trace:
        tr = Trace(question=question, agent=self.name, on_event=on_event)
        messages = list(messages) if messages else self.messages(question)
        tools = self.tools.openai_tools(self.tool_names)
        n_calls, final, status = 0, "", "ok"
        if self.require_first_tool and not any(m.get("role") == "tool" for m in messages):
            t0 = time.time()
            args = {"query": question, "top_k": self.top_k}
            r = await self.tools.call("web_search", args)
            text = r.text if len(r.text) <= self.max_tool_chars else r.text[:self.max_tool_chars] + "...(truncated)"
            tr.add("tool", t0, name="web_search", args=args, result=text, error=r.error, attempts=r.attempts,
                   forced=True)
            messages.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_forced_0", "type": "function", "function": {
                    "name": "web_search", "arguments": json.dumps(args, ensure_ascii=False)}}]})
            messages.append({"role": "tool", "tool_call_id": "call_forced_0", "content": text})
            n_calls = 1
        try:
            for turn in range(1, self.max_turns + 1):
                budget_left = self.max_tool_calls - n_calls
                force_answer = budget_left <= 0 or turn == self.max_turns
                t0 = time.time()
                res = await self.llm.chat(messages, tools=tools, tool_choice="none" if force_answer else "auto",
                                          temperature=self.temperature, max_tokens=self.max_tokens)
                tr.usage.add(res.usage)
                msg = res.message
                tcs = list(msg.tool_calls or []) if not force_answer else []
                tr.add("llm", t0, turn=turn, text=msg.content or "", finish=res.finish_reason,
                       reasoning=getattr(msg, "reasoning_content", None),
                       tool_calls=[{"name": tc.function.name, "arguments": tc.function.arguments} for tc in tcs],
                       prompt_tokens=res.usage.prompt, completion_tokens=res.usage.completion)
                assistant = {"role": "assistant", "content": msg.content or ""}
                if tcs:
                    assistant["tool_calls"] = [{"id": tc.id, "type": "function", "function": {
                        "name": tc.function.name, "arguments": tc.function.arguments}} for tc in tcs]
                messages.append(assistant)
                if not tcs:
                    final = msg.content or ""
                    break
                run_now = tcs[:min(self.max_parallel, budget_left)]
                results = await asyncio.gather(*[self._exec(tc) for tc in run_now])
                for tc, (args, r, t_start) in zip(run_now, results):
                    text = r.text if len(r.text) <= self.max_tool_chars else r.text[:self.max_tool_chars] + "...(truncated)"
                    tr.add("tool", t_start, name=tc.function.name, args=args, result=text, error=r.error,
                           attempts=r.attempts)
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": text})
                for tc in tcs[len(run_now):]:
                    messages.append({"role": "tool", "tool_call_id": tc.id,
                                     "content": "Not executed: per-turn or total tool-call budget reached."})
                n_calls += len(run_now)
        except Exception as e:
            tr.add("error", time.time(), error=f"{type(e).__name__}: {str(e)[:300]}")
            status = "error"
        tr.final_text = final
        tr.answer = extract_answer(final)
        if tr.answer is None and final.strip():   # answered without the <answer> tag: still grade the text
            tr.answer = final.strip()[:500]
        tr.add("final", time.time(), answer=tr.answer, status=status)
        tr.messages = messages
        return tr.finish(status)
