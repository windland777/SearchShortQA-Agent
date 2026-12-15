"""Ambiguity detection for the agent's clarification step.

Finding from IntentDisambigRL: whether an AmbigQA question is ambiguous is barely recoverable from the question TEXT
(DeepSeek AUC 0.56 on val200). AmbigQA annotators labelled ambiguity after searching Wikipedia and finding several
answers, so the signal should live in the EVIDENCE. This module asks the same LLM the same question with or without the
retrieved snippets, so the effect of evidence can be measured in isolation:

  mode="text"      question only
  mode="evidence"  question + web_search(question) snippets (one search through the MCP tool)

Output: probability (0-1), the plausible interpretations with their answers (used to phrase a clarifying question or a
multi-answer reply), and usage. The agent asks for clarification when probability >= threshold.
"""
import json
import os
import re
import time

from agent.llm import LLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE = open(os.path.join(ROOT, "prompts", "ambig_detect.txt"), encoding="utf-8").read()
EVIDENCE_HEADER = ("\nWeb search results for the question are below. Use them: if they show different answers for "
                   "different readings of the question, it is ambiguous.\n{snippets}\n")


def parse_detection(text: str) -> tuple[float | None, list[dict]]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None, []
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        p = re.search(r'"ambiguous_probability"\s*:\s*(\d+)', text)
        return (int(p.group(1)) / 100 if p else None), []
    p = obj.get("ambiguous_probability")
    interps = [x for x in obj.get("interpretations") or [] if isinstance(x, dict)]
    try:
        return min(max(float(p) / 100, 0.0), 1.0), interps
    except (TypeError, ValueError):
        return None, interps


class AmbiguityDetector:
    def __init__(self, llm: LLM, tools=None, mode: str = "evidence", top_k: int = 5, max_snippet_chars: int = 3000,
                 threshold: float = 0.5):
        assert mode in ("text", "evidence")
        self.llm, self.tools, self.mode, self.top_k = llm, tools, mode, top_k
        self.max_snippet_chars, self.threshold = max_snippet_chars, threshold

    async def detect(self, question: str, snippets: str | None = None) -> dict:
        t0 = time.time()
        evidence, search_error = "", None
        if self.mode == "evidence":
            if snippets is None:
                r = await self.tools.call("web_search", {"query": question, "top_k": self.top_k})
                snippets, search_error = r.text, r.error
            evidence = EVIDENCE_HEADER.format(snippets=snippets[:self.max_snippet_chars])
        prompt = TEMPLATE.format(evidence_block=evidence, question=question)
        res = await self.llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=600,
                                  response_format={"type": "json_object"})
        prob, interps = parse_detection(res.text)
        return {"probability": prob, "ambiguous": prob is not None and prob >= self.threshold,
                "interpretations": interps, "snippets": snippets if self.mode == "evidence" else None,
                "search_error": search_error, "raw": res.text, "latency_s": time.time() - t0,
                "cost_cny": res.usage.cost_cny, "prompt_tokens": res.usage.prompt,
                "completion_tokens": res.usage.completion}

    @staticmethod
    def clarifying_question(question: str, interpretations: list[dict]) -> str:
        """A user-facing clarification built from the detected readings."""
        opts = [i.get("interpretation", "").strip() for i in interpretations if i.get("interpretation")]
        if len(opts) < 2:
            return ""
        lines = "\n".join(f"{k}. {o}" for k, o in enumerate(opts[:5], 1))
        return f"Your question could mean different things:\n{lines}\nWhich one do you mean?"
