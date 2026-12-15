"""Tool access for the agents through MCP.

MCPTools keeps ONE client session open (streamable HTTP or stdio) and lets many concurrent agent runs call tools on it.
Each call has a timeout and an optional retry policy; a failed call returns an error text instead of raising, because the
model has to see (and handle) tool failures. The SSQA model was trained with the error sentence ERROR_TEXT, so failures
of web_search are reported to it with exactly that sentence.
"""
import asyncio
import contextlib
import time
from dataclasses import dataclass
from typing import Any

from mcp_server.search_backend import ERROR_TEXT


@dataclass
class ToolResult:
    text: str
    error: str | None
    attempts: int
    latency: float


class MCPTools:
    def __init__(self, url: str | None = "http://127.0.0.1:8765/mcp", stdio_cmd: list[str] | None = None,
                 timeout: float = 30, retries: int = 0, retry_backoff: float = 0.5):
        self.url, self.stdio_cmd = url, stdio_cmd
        self.timeout, self.retries, self.retry_backoff = timeout, retries, retry_backoff
        self.session = None
        self.tools: list[Any] = []
        self._stack = contextlib.AsyncExitStack()

    async def __aenter__(self) -> "MCPTools":
        from mcp import ClientSession, StdioServerParameters

        if self.stdio_cmd:
            from mcp.client.stdio import stdio_client

            read, write = await self._stack.enter_async_context(
                stdio_client(StdioServerParameters(command=self.stdio_cmd[0], args=self.stdio_cmd[1:])))
        else:
            from mcp.client.streamable_http import streamablehttp_client

            read, write, _ = await self._stack.enter_async_context(streamablehttp_client(self.url))
        self.session = await self._stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()
        self.tools = (await self.session.list_tools()).tools
        return self

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tools]

    def openai_tools(self, names: list[str] | None = None) -> list[dict]:
        """Convert MCP tools to chat completion function schemas."""
        return [{"type": "function", "function": {"name": t.name, "description": t.description or "",
                                                  "parameters": t.inputSchema}}
                for t in self.tools if names is None or t.name in names]

    async def call(self, name: str, arguments: dict) -> ToolResult:
        t0, attempts = time.time(), 0
        while True:
            attempts += 1
            try:
                res = await asyncio.wait_for(self.session.call_tool(name, arguments), timeout=self.timeout)
                text = "\n".join(c.text for c in res.content if getattr(c, "type", "") == "text")
                error = "tool_error" if res.isError else ("search_failed" if text.strip() == ERROR_TEXT else None)
            except asyncio.TimeoutError:
                text, error = ERROR_TEXT if name == "web_search" else f"Tool {name} timed out.", "timeout"
            except Exception as e:  # transport errors etc.
                text = ERROR_TEXT if name == "web_search" else f"Tool {name} failed: {type(e).__name__}"
                error = f"exception:{type(e).__name__}"
            if error is None or attempts > self.retries:
                return ToolResult(text, error, attempts, time.time() - t0)
            await asyncio.sleep(self.retry_backoff * attempts)


class FakeTools:
    """In-process stand-in for tests: a dict query -> text, or a callable."""

    def __init__(self, responder, names=("web_search", "fetch_page")):
        self.responder, self._names = responder, list(names)
        self.calls: list[tuple[str, dict]] = []

    @property
    def names(self) -> list[str]:
        return self._names

    def openai_tools(self, names=None) -> list[dict]:
        return [{"type": "function", "function": {"name": n, "description": n, "parameters": {
            "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}
                for n in self._names if names is None or n in names]

    async def call(self, name: str, arguments: dict) -> ToolResult:
        self.calls.append((name, arguments))
        text = self.responder(name, arguments) if callable(self.responder) else self.responder.get(
            arguments.get("query", ""), ERROR_TEXT)
        return ToolResult(text, None if text != ERROR_TEXT else "search_failed", 1, 0.0)
