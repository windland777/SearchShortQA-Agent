"""Clarify-before-answering wrapper around any agent.

  1. detect: AmbiguityDetector (by default evidence-based: one web search + an LLM judgment)
  2. if P(ambiguous) >= threshold and at least two distinct readings were found -> stop and return a clarifying
     question (status "clarify", the readings in trace.clarify_options); the caller asks the user and calls run() again
     with the chosen reading (or with clarify=False to answer the original question anyway)
  3. otherwise run the wrapped agent unchanged

The detector's cost/latency are added to the trace, so the eval harness sees the full price of clarifying.
"""
import time

from agent.clarify import AmbiguityDetector
from agent.trace import Trace


class ClarifyingAgent:
    def __init__(self, agent, detector: AmbiguityDetector, threshold: float = 0.5, name: str | None = None):
        self.agent, self.detector, self.threshold = agent, detector, threshold
        self.name = name or f"{agent.name}+clarify"
        self.llm = agent.llm
        self.protocol = agent.protocol

    async def run(self, question: str, on_event=None, clarify: bool = True) -> Trace:
        if not clarify:
            return await self.agent.run(question, on_event=on_event)
        t0 = time.time()
        det = await self.detector.detect(question)
        options = [i for i in det["interpretations"] if i.get("interpretation")]
        ambiguous = det["probability"] is not None and det["probability"] >= self.threshold and len(options) >= 2
        probe = Trace(question=question, agent=self.name, on_event=on_event)
        probe.add("clarify_check", t0, probability=det["probability"], ambiguous=ambiguous,
                  interpretations=options, search_error=det.get("search_error"), cost_cny=det["cost_cny"])
        if not ambiguous:
            tr = await self.agent.run(question, on_event=on_event)
            tr.events = probe.events + tr.events
            tr.usage.cost_cny += det["cost_cny"]
            tr.t_start = probe.t_start
            return tr
        text = AmbiguityDetector.clarifying_question(question, options)
        probe.final_text, probe.answer = text, None
        probe.clarify_options = options
        probe.usage.cost_cny += det["cost_cny"]
        probe.add("final", time.time(), answer=None, clarification=text, status="clarify")
        return probe.finish("clarify")
