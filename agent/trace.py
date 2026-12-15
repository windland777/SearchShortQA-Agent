"""Per-run trace: a flat list of timed events (llm calls, tool calls, the final answer) plus usage/cost totals.

Every agent run returns a Trace; the eval harness writes them as JSONL and the web UI streams the events live.
"""
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable


@dataclass
class Event:
    kind: str                      # llm | tool | final | error | info
    t0: float
    t1: float
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def latency(self) -> float:
        return self.t1 - self.t0


@dataclass
class Usage:
    prompt: int = 0
    cached: int = 0
    completion: int = 0
    cost_cny: float = 0.0
    llm_calls: int = 0

    def add(self, other: "Usage") -> None:
        self.prompt += other.prompt
        self.cached += other.cached
        self.completion += other.completion
        self.cost_cny += other.cost_cny
        self.llm_calls += other.llm_calls


@dataclass
class Trace:
    question: str
    agent: str
    t_start: float = field(default_factory=time.time)
    t_end: float = 0.0
    events: list[Event] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    answer: str | None = None          # text inside <answer> before <cite> (None if no answer block)
    final_text: str = ""               # the full model output (what a grader / format check sees)
    status: str = "running"            # ok | length | error
    on_event: Callable[[Event], None] | None = field(default=None, repr=False)
    messages: list[dict] | None = field(default=None, repr=False)   # fc agents: the chat history (multi-turn use)

    def add(self, kind: str, t0: float, **data) -> Event:
        ev = Event(kind, t0, time.time(), data)
        self.events.append(ev)
        if self.on_event:
            self.on_event(ev)
        return ev

    def finish(self, status: str) -> "Trace":
        self.status, self.t_end = status, time.time()
        return self

    # ---- summaries used by the eval harness
    @property
    def latency(self) -> float:
        return (self.t_end or time.time()) - self.t_start

    def tool_calls(self, name: str | None = None) -> list[Event]:
        return [e for e in self.events if e.kind == "tool" and (name is None or e.data.get("name") == name)]

    def summary(self) -> dict[str, Any]:
        tools = self.tool_calls()
        return {
            "status": self.status,
            "latency_s": round(self.latency, 3),
            "llm_s": round(sum(e.latency for e in self.events if e.kind == "llm"), 3),
            "tool_s": round(sum(e.latency for e in tools), 3),
            "searches": len(self.tool_calls("web_search")),
            "fetches": len(self.tool_calls("fetch_page")),
            "tool_errors": sum(bool(e.data.get("error")) for e in tools),
            "tool_retries": sum(e.data.get("attempts", 1) - 1 for e in tools),
            "llm_calls": self.usage.llm_calls,
            "prompt_tokens": self.usage.prompt,
            "cached_tokens": self.usage.cached,
            "completion_tokens": self.usage.completion,
            "cost_cny": round(self.usage.cost_cny, 6),
        }

    def to_dict(self) -> dict[str, Any]:
        return {"question": self.question, "agent": self.agent, "answer": self.answer, "final_text": self.final_text,
                **self.summary(), "events": [{**asdict(e), "latency": round(e.latency, 3)} for e in self.events]}
