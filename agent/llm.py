"""Model client for local vLLM endpoints and the DeepSeek API.

- `complete()` = raw completions from token IDs to keep inference aligned with the training format
- `chat()`     = chat completions with tools (function-calling protocol)
- retries with backoff on rate limits / timeouts / 5xx; never retries 402 (out of balance)
- usage + cost per call (DeepSeek reports cache hits as prompt_cache_hit_tokens, vLLM as prompt_tokens_details)
- a hard cost cap per client (`max_cost_cny`): calls are refused once the running cost estimate reaches it
"""
import asyncio
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import openai

from agent.trace import Usage


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Price:
    """CNY per 1M tokens."""
    hit: float = 0.0
    miss: float = 0.0
    out: float = 0.0

    def cost(self, prompt: int, cached: int, completion: int) -> float:
        return (cached * self.hit + (prompt - cached) * self.miss + completion * self.out) / 1e6


@dataclass
class CallResult:
    text: str
    usage: Usage
    finish_reason: str | None
    latency: float
    message: Any = None            # chat: the assistant message object (content, tool_calls, reasoning_content)


@dataclass
class LLM:
    base_url: str
    model: str
    api_key: str | None = None
    api_key_file: str | None = None
    price: Price = field(default_factory=Price)
    extra_body: dict = field(default_factory=dict)
    timeout: float = 300
    max_retries: int = 4
    max_concurrency: int = 64
    max_cost_cny: float | None = None

    def __post_init__(self):
        key = self.api_key
        if key is None and self.api_key_file:
            # utf-8-sig: tolerate a BOM (PowerShell pipes add one). The key is never logged.
            key = open(os.path.expanduser(self.api_key_file), encoding="utf-8-sig").read().strip()
        self.client = openai.AsyncOpenAI(base_url=self.base_url, api_key=key or "EMPTY", timeout=self.timeout,
                                         max_retries=0)
        self._sem = asyncio.Semaphore(self.max_concurrency)
        self._lock = threading.Lock()
        self.total = Usage()

    # ------------------------------------------------------------------ accounting
    def _usage(self, u) -> Usage:
        if u is None:
            return Usage(llm_calls=1)
        cached = getattr(u, "prompt_cache_hit_tokens", None)
        if cached is None:
            details = getattr(u, "prompt_tokens_details", None)
            cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
        prompt, completion = u.prompt_tokens or 0, u.completion_tokens or 0
        us = Usage(prompt=prompt, cached=cached, completion=completion, llm_calls=1,
                   cost_cny=self.price.cost(prompt, cached, completion))
        with self._lock:
            self.total.add(us)
        return us

    def _check_budget(self) -> None:
        if self.max_cost_cny is not None and self.total.cost_cny >= self.max_cost_cny:
            raise BudgetExceeded(f"{self.model}: cost cap CNY {self.max_cost_cny} reached ({self.total.cost_cny:.3f})")

    async def _call(self, fn):
        self._check_budget()
        for attempt in range(self.max_retries + 1):
            try:
                async with self._sem:
                    return await fn()
            except openai.APIStatusError as e:
                if e.status_code == 402 or attempt == self.max_retries or not (e.status_code == 429 or e.status_code >= 500):
                    raise
            except (openai.APITimeoutError, openai.APIConnectionError):
                if attempt == self.max_retries:
                    raise
            await asyncio.sleep(min(2 ** attempt, 20))

    # ------------------------------------------------------------------ API
    async def complete(self, prompt_ids: list[int], max_tokens: int, stop: list[str] | None = None,
                       temperature: float = 0.0, **extra) -> CallResult:
        t0 = time.time()
        r = await self._call(lambda: self.client.completions.create(
            model=self.model, prompt=prompt_ids, max_tokens=max_tokens, temperature=temperature, stop=stop,
            extra_body={**self.extra_body, **extra}))
        c = r.choices[0]
        return CallResult(c.text, self._usage(r.usage), c.finish_reason, time.time() - t0)

    async def chat(self, messages: list[dict], tools: list[dict] | None = None, tool_choice: str | None = None,
                   temperature: float = 0.0, max_tokens: int | None = None, **extra) -> CallResult:
        t0 = time.time()
        kw: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": temperature,
                              "extra_body": {**self.extra_body, **extra}}
        if tools:
            kw["tools"] = tools
            if tool_choice:
                kw["tool_choice"] = tool_choice
        if max_tokens:
            kw["max_tokens"] = max_tokens
        r = await self._call(lambda: self.client.chat.completions.create(**kw))
        c = r.choices[0]
        return CallResult(c.message.content or "", self._usage(r.usage), c.finish_reason, time.time() - t0, c.message)
