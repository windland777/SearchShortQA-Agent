"""Tag-protocol agent: runs the SearchShortQA model in its own training-time format, token for token.

The model requests a tool by writing `<google_search>query</google_search>`. The
agent drives vLLM's raw completions endpoint with TOKEN IDS and appends the tool turns itself. The wire format follows the
training/eval loop (verl tool_agent_loop + the SSQA patches):

  prompt_ids = chat_template([system, user], add_generation_prompt=True)
  loop:
    generate greedily, stop at '</google_search>' (stop string kept), max_tokens = max_model_len - len(prompt_ids)
    keep the text up to the first '</google_search>' and RE-ENCODE it (verl re-encodes the returned text)
    on the 6th assistant turn a tool call is replaced by the fixed fallback answer
    stop if: response >= 4096 tokens | 6 assistant turns | 5 tool turns | no tool call in this turn
    tool turn: web_search(query) -> text cut to 2048 chars (middle) -> chat_template([{"role": "tool", ...}],
               add_generation_prompt=True), i.e. "<|im_start|>user\n<tool_response>\n...\n</tool_response><|im_end|>\n
               <|im_start|>assistant\n", appended WITHOUT closing the assistant turn (as in training)
  response = decode(response_ids[:4096], skip_special_tokens=True)

Going through the chat API instead would close every assistant turn with <|im_end|> and render tool turns differently,
i.e. a token sequence the model never saw in training.
"""
import json
import re
import time

from agent.answer import extract_answer
from agent.llm import LLM
from agent.trace import Trace

FALLBACK = "\n<answer>Cannot determine an answer based on the available information.</answer>"
STOP = "</google_search>"
_CALL_RE = re.compile(r"<google_search>\s*.*?\s*</google_search>", re.S)
_PARSE_RE = re.compile(r"<google_search>\s*(.*?)\s*</google_search>", re.S)


def parse_tool_calls(text: str) -> list[str]:
    """Same logic as verl's CustomToolParser: all <google_search>..</google_search> after the first opening tag,
    each must full-match the pattern."""
    if "<google_search" not in text or STOP not in text:
        return []
    i = text.find("<google_search>")
    if i < 0:
        return []
    out = []
    for m in _CALL_RE.findall(text[i:]):
        p = _PARSE_RE.fullmatch(m.strip())
        if p:
            out.append(p.group(1))
    return out


def truncate_middle(text: str, n: int) -> str:
    if len(text) <= n:
        return text
    half = n // 2
    return text[:half] + "...(truncated)..." + text[-half:]


class TagAgent:
    protocol = "tag"

    def __init__(self, name: str, llm: LLM, tools, tokenizer_path: str, system_prompt: str, user_template: str,
                 max_assistant_turns: int = 6, max_user_turns: int = 5, response_length: int = 4096,
                 max_model_len: int = 6144, max_tool_chars: int = 2048, temperature: float = 0.0, top_k: int = 5):
        from transformers import AutoTokenizer

        self.name, self.llm, self.tools = name, llm, tools
        self.tok = AutoTokenizer.from_pretrained(tokenizer_path)
        self.system_prompt, self.user_template = system_prompt, user_template
        self.max_assistant_turns, self.max_user_turns = max_assistant_turns, max_user_turns
        self.response_length, self.max_model_len, self.max_tool_chars = response_length, max_model_len, max_tool_chars
        self.temperature, self.top_k = temperature, top_k
        # verl strips the template's default system prefix from tool-turn tokens (empty for Qwen3)
        self._sys_prefix = self.tok.apply_chat_template([{}], add_generation_prompt=False, tokenize=True)

    def messages(self, question: str) -> list[dict]:
        return [{"role": "system", "content": self.system_prompt},
                {"role": "user", "content": self.user_template.replace("{question}", question)}]

    def _tool_ids(self, text: str) -> list[int]:
        ids = self.tok.apply_chat_template([{"role": "tool", "content": text}], add_generation_prompt=True,
                                           tokenize=True)
        return ids[len(self._sys_prefix):]

    async def run(self, question: str, on_event=None) -> Trace:
        tr = Trace(question=question, agent=self.name, on_event=on_event)
        prompt_ids = self.tok.apply_chat_template(self.messages(question), add_generation_prompt=True, tokenize=True)
        response_ids: list[int] = []
        assistant_turns = user_turns = 0
        status = "ok"
        try:
            while True:
                t0 = time.time()
                res = await self.llm.complete(prompt_ids, max_tokens=self.max_model_len - len(prompt_ids), stop=[STOP],
                                              temperature=self.temperature, include_stop_str_in_output=True,
                                              skip_special_tokens=True)
                tr.usage.add(res.usage)
                text = res.text
                if STOP in text:
                    text = text[:text.index(STOP) + len(STOP)]
                last_turn = assistant_turns + 1 >= self.max_assistant_turns
                forced = last_turn and bool(parse_tool_calls(text))
                if forced:
                    text += FALLBACK
                tr.add("llm", t0, turn=assistant_turns + 1, text=text, finish=res.finish_reason, forced_fallback=forced,
                       prompt_tokens=res.usage.prompt, completion_tokens=res.usage.completion)
                ids = self.tok.encode(text, add_special_tokens=False)
                assistant_turns += 1
                response_ids += ids
                prompt_ids = prompt_ids + ids
                if len(response_ids) >= self.response_length:
                    status = "length"
                    break
                if assistant_turns >= self.max_assistant_turns or user_turns >= self.max_user_turns:
                    break
                queries = parse_tool_calls(text)
                if not queries:
                    break
                t0 = time.time()
                r = await self.tools.call("web_search", {"query": queries[0], "top_k": self.top_k})
                tool_text = truncate_middle(r.text, self.max_tool_chars)
                tr.add("tool", t0, name="web_search", args={"query": queries[0]}, result=tool_text, error=r.error,
                       attempts=r.attempts)
                ids = self._tool_ids(tool_text)
                if len(response_ids) + len(ids) >= self.response_length:  # verl drops a tool turn that overflows
                    status = "length"
                    break
                user_turns += 1
                response_ids += ids
                prompt_ids = prompt_ids + ids
        except Exception as e:  # LLM/server failure: record and return what we have
            tr.add("error", time.time(), error=f"{type(e).__name__}: {str(e)[:300]}")
            status = "error"
        tr.final_text = self.tok.decode(response_ids[:self.response_length], skip_special_tokens=True)
        tr.answer = extract_answer(tr.final_text)
        tr.add("final", time.time(), answer=tr.answer, status=status)
        return tr.finish(status)
