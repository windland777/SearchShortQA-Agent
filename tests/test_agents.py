"""Offline tests with fake LLMs and fake tools (no GPU, no network).

  ~/venvs/agent/bin/python -m pytest -q tests
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

from agent.answer import citation_stats, extract_answer, tag_format_ok
from agent.fc_agent import FCAgent
from agent.llm import CallResult
from agent.tag_agent import FALLBACK, TagAgent, parse_tool_calls, truncate_middle
from agent.tools import FakeTools
from agent.trace import Usage
from mcp_server.search_backend import ERROR_TEXT

from pathlib import Path
TOKENIZER = str(Path.home() / "models/Qwen3-1.7B-ssqa-sft")
SNIP = "<snippet id=S_abcdefg>\nTitle: T\nURL: http://x\nText: Paris is the capital of France.\n</snippet>"


class FakeCompletionLLM:
    """Returns canned texts in order and records the prompt ids of every call."""

    def __init__(self, outputs):
        self.outputs, self.prompts, self.max_tokens = list(outputs), [], []
        self.total = Usage()

    async def complete(self, prompt_ids, max_tokens, stop=None, temperature=0.0, **extra):
        self.prompts.append(list(prompt_ids))
        self.max_tokens.append(max_tokens)
        return CallResult(self.outputs.pop(0), Usage(prompt=len(prompt_ids), llm_calls=1), "stop", 0.0)


def make_tag_agent(llm, tools, **kw):
    return TagAgent("t", llm, tools, TOKENIZER, "SYS", "Q: {question}", **kw)


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------- parsing helpers
def test_parse_tool_calls_matches_training_parser():
    assert parse_tool_calls("<think>a</think>\n<google_search>\n capital of France \n</google_search>") == ["capital of France"]
    assert parse_tool_calls("<think>no call</think><answer>x</answer>") == []
    assert parse_tool_calls("<google_search>unclosed") == []
    # an opening tag inside the thinking swallows the text up to the real call (same quirk as verl's parser)
    assert parse_tool_calls("<think>use <google_search> now</think>\n<google_search>q</google_search>") == [
        "now</think>\n<google_search>q"]


def test_truncate_middle():
    assert truncate_middle("abc", 10) == "abc"
    t = truncate_middle("a" * 50 + "b" * 50, 20)
    assert t.startswith("a" * 10) and t.endswith("b" * 10) and "...(truncated)..." in t


def test_answer_helpers():
    out = '<think>x</think>\n<google_search>q</google_search>user\n<tool_response>\n' + SNIP + \
          '\n</tool_response>\nassistant\n<think>y</think>\n<answer>\nParis<cite id="S_abcdefg">ev</cite>\n</answer>'
    assert extract_answer(out) == "Paris"
    assert citation_stats(out) == (True, True)
    assert tag_format_ok(out) == 1.0
    assert tag_format_ok(out.replace("S_abcdefg\">", "S_zzzzzzz\">")) == 1.0   # format does not check ids
    assert citation_stats(out.replace('cite id="S_abcdefg"', 'cite id="S_zzzzzzz"')) == (True, False)


# ---------------------------------------------------------------- tag protocol = training-time token sequence
def test_tag_agent_token_sequence():
    t1 = "<think>\nplan\n</think>\n\n<google_search>\ncapital of France\n</google_search>"
    t2 = '<think>\nfound\n</think>\n\n<answer>\nParis<cite id="S_abcdefg">Paris is the capital.</cite>\n</answer>'
    llm, tools = FakeCompletionLLM([t1 + "\nIGNORED AFTER STOP", t2]), FakeTools({"capital of France": SNIP})
    ag = make_tag_agent(llm, tools)
    tr = run(ag.run("capital of France?"))
    tok = ag.tok
    p0 = tok.apply_chat_template([{"role": "system", "content": "SYS"}, {"role": "user", "content": "Q: capital of France?"}],
                                 add_generation_prompt=True, tokenize=True)
    tool_block = "<|im_start|>user\n<tool_response>\n" + SNIP + "\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
    expected_p1 = p0 + tok.encode(t1, add_special_tokens=False) + tok.encode(tool_block, add_special_tokens=False)
    assert llm.prompts[0] == p0
    assert llm.prompts[1] == expected_p1                  # assistant turn NOT closed with <|im_end|>, as in training
    assert llm.max_tokens == [6144 - len(p0), 6144 - len(expected_p1)]
    assert tools.calls == [("web_search", {"query": "capital of France", "top_k": 5})]
    assert tr.answer == "Paris" and tr.status == "ok"
    assert tag_format_ok(tr.final_text) == 1.0
    assert tr.final_text.startswith("<think>") and "user\n<tool_response>" in tr.final_text


def test_tag_agent_forced_fallback_on_last_turn():
    call = "<think>\nmore\n</think>\n\n<google_search>\nq\n</google_search>"
    llm, tools = FakeCompletionLLM([call] * 6), FakeTools(lambda n, a: SNIP)
    tr = run(make_tag_agent(llm, tools).run("q?"))
    assert len(llm.prompts) == 6 and len(tools.calls) == 5      # 5 tool turns, the 6th call is answered by the loop
    assert tr.final_text.endswith(FALLBACK.strip())
    assert tr.answer.startswith("Cannot determine")
    assert tag_format_ok(tr.final_text) == 0.5


def test_tag_agent_tool_failure_is_shown_to_model():
    t1 = "<think>a</think>\n<google_search>\nq\n</google_search>"
    t2 = "<think>b</think>\n<answer>\nCannot determine an answer based on the available information.\n</answer>"
    llm, tools = FakeCompletionLLM([t1, t2]), FakeTools({})          # unknown query -> ERROR_TEXT
    tr = run(make_tag_agent(llm, tools).run("q?"))
    assert ERROR_TEXT in tr.final_text
    assert tr.summary()["tool_errors"] == 1


def test_tag_agent_response_budget():
    long = "<think>" + "word " * 300 + "</think>\n<google_search>\nq\n</google_search>"
    llm, tools = FakeCompletionLLM([long] * 6), FakeTools(lambda n, a: SNIP * 3)
    tr = run(make_tag_agent(llm, tools, response_length=600).run("q?"))
    assert tr.status == "length"
    assert len(make_tag_agent(llm, tools).tok.encode(tr.final_text, add_special_tokens=False)) <= 610


# ---------------------------------------------------------------- function-calling protocol
def tc(i, name, args):
    return SimpleNamespace(id=f"call_{i}", type="function", function=SimpleNamespace(name=name, arguments=args))


class FakeChatLLM:
    def __init__(self, messages):
        self.replies, self.calls = list(messages), []
        self.total = Usage()

    async def chat(self, messages, tools=None, tool_choice=None, temperature=0.0, max_tokens=None, **extra):
        self.calls.append({"messages": json.loads(json.dumps(messages)), "tool_choice": tool_choice})
        m = self.replies.pop(0)
        return CallResult(m.content or "", Usage(llm_calls=1), "stop", 0.0, m)


def msg(content="", calls=None):
    return SimpleNamespace(content=content, tool_calls=calls, reasoning_content=None)


def make_fc(llm, tools, **kw):
    return FCAgent("f", llm, tools, "SYS", "Q: {question}", **kw)


def test_fc_agent_parallel_calls_and_answer():
    llm = FakeChatLLM([msg(calls=[tc(1, "web_search", '{"query": "a"}'), tc(2, "web_search", '{"query": "b"}')]),
                       msg('<answer>Paris<cite id="S_abcdefg">x</cite></answer>')])
    tools = FakeTools(lambda n, a: SNIP)
    tr = run(make_fc(llm, tools).run("q?"))
    assert [c[1]["query"] for c in tools.calls] == ["a", "b"]
    second = llm.calls[1]["messages"]
    assert second[2]["role"] == "assistant" and len(second[2]["tool_calls"]) == 2
    assert [m["tool_call_id"] for m in second[3:5]] == ["call_1", "call_2"]
    assert tr.answer == "Paris" and tr.summary()["searches"] == 2


def test_fc_agent_budget_forces_answer_and_bad_args():
    llm = FakeChatLLM([msg(calls=[tc(1, "web_search", "{not json")]),
                       msg(calls=[tc(2, "web_search", '{"query": "x"}')]),
                       msg("<answer>X</answer>")])
    tools = FakeTools(lambda n, a: SNIP)
    tr = run(make_fc(llm, tools, max_tool_calls=2).run("q?"))
    tool_msgs = [m for m in llm.calls[1]["messages"] if m["role"] == "tool"]
    assert tool_msgs[0]["content"].startswith("Invalid arguments")       # model sees the error, run continues
    assert [c["tool_choice"] for c in llm.calls] == ["auto", "auto", "none"]   # budget used up -> answer forced
    assert len(tools.calls) == 1 and tr.answer == "X"


def test_parse_detection():
    from agent.clarify import parse_detection
    p, it = parse_detection('{"interpretations": [{"interpretation": "a", "answer": "1"}, {"interpretation": "b", '
                            '"answer": "2"}], "ambiguous_probability": 85}')
    assert p == 0.85 and len(it) == 2
    assert parse_detection("no json here") == (None, [])
    assert parse_detection('{"ambiguous_probability": 140}')[0] == 1.0


class FakeDetector:
    def __init__(self, prob, interps):
        self.prob, self.interps = prob, interps

    async def detect(self, question):
        return {"probability": self.prob, "interpretations": self.interps, "cost_cny": 0.001, "search_error": None}


def test_clarifying_agent_asks_or_answers():
    from agent.clarifying_agent import ClarifyingAgent
    two = [{"interpretation": "the 1992 song", "answer": "Shai"}, {"interpretation": "the 1996 cover", "answer": "East 17"}]
    inner = make_fc(FakeChatLLM([msg("<answer>Shai</answer>")]), FakeTools(lambda n, a: SNIP))
    tr = run(ClarifyingAgent(inner, FakeDetector(0.9, two)).run("Who sang if i ever fall in love?"))
    assert tr.status == "clarify" and tr.answer is None and "1. the 1992 song" in tr.final_text
    tr = run(ClarifyingAgent(inner, FakeDetector(0.2, two[:1])).run("Who sang if i ever fall in love?"))
    assert tr.status == "ok" and tr.answer == "Shai" and tr.events[0].kind == "clarify_check"
    # high probability but a single reading -> answer instead of asking an empty question
    inner2 = make_fc(FakeChatLLM([msg("<answer>Shai</answer>")]), FakeTools(lambda n, a: SNIP))
    assert run(ClarifyingAgent(inner2, FakeDetector(0.9, two[:1])).run("q")).status == "ok"


def test_fc_agent_forced_first_search():
    llm = FakeChatLLM([msg("<answer>Paris</answer>")])
    tools = FakeTools(lambda n, a: SNIP)
    tr = run(make_fc(llm, tools, require_first_tool=True).run("capital of France?"))
    assert tools.calls == [("web_search", {"query": "capital of France?", "top_k": 5})]
    hist = llm.calls[0]["messages"]
    assert hist[2]["tool_calls"][0]["id"] == "call_forced_0" and hist[3]["tool_call_id"] == "call_forced_0"
    assert tr.answer == "Paris" and tr.summary()["searches"] == 1


def test_fc_agent_unknown_tool():
    llm = FakeChatLLM([msg(calls=[tc(1, "delete_files", "{}")]), msg("<answer>Y</answer>")])
    tr = run(make_fc(llm, FakeTools(lambda n, a: SNIP)).run("q?"))
    assert "Unknown tool" in [m for m in llm.calls[1]["messages"] if m["role"] == "tool"][0]["content"]
    assert tr.answer == "Y"
