"""MCP tool server: web_search + fetch_page.

Clients can connect over stdio or Streamable HTTP.
  stdio            : python -m mcp_server.server --transport stdio          (spawned by a client)
  streamable-http  : python -m mcp_server.server --port 8765                 (one shared server for concurrent agents;
                                                                              endpoint http://127.0.0.1:8765/mcp)
Blocking search calls run in worker threads, at most --max-concurrency at a time (a simple global rate limit).
GET /stats returns the backend counters (cache hits, live calls, injected faults).
"""
import argparse
import os

import anyio
import httpx
from mcp.server.fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

from mcp_server.search_backend import ERROR_TEXT, SearchBackend

ap = argparse.ArgumentParser()
ap.add_argument("--transport", default="streamable-http", choices=["stdio", "streamable-http"])
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8765)
ap.add_argument("--cache", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache",
                                                 "search.sqlite"))
ap.add_argument("--backend", default=os.getenv("SEARCH_BACKEND", "yandex"))
ap.add_argument("--max-concurrency", type=int, default=32)
ap.add_argument("--fault-rate", type=float, default=float(os.getenv("SEARCH_FAULT_RATE", "0")))
ap.add_argument("--fault-mode", default=os.getenv("SEARCH_FAULT_MODE", "error"), choices=["error", "timeout"])
ap.add_argument("--fault-timeout", type=float, default=20, help="search timeout (also the injected-timeout delay)")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

backend = SearchBackend(cache_path=args.cache, backend=args.backend, timeout=args.fault_timeout,
                        fault_rate=args.fault_rate, fault_mode=args.fault_mode, seed=args.seed)
limiter = anyio.CapacityLimiter(args.max_concurrency)
mcp = FastMCP("web-search", host=args.host, port=args.port, stateless_http=True,
              instructions="Web search (snippets with ids S_xxxxxxx) and page fetching for question answering.")


@mcp.tool()
async def web_search(query: str, top_k: int = 5) -> str:
    """Search the web and return up to top_k result snippets.

    Each snippet looks like:
    <snippet id=S_xxxxxxx>
    Title: ...
    URL: ...
    Text: ...
    </snippet>
    Cite snippet ids in your answer. On failure the tool returns an error sentence instead of snippets.
    """
    if not query.strip():
        return ERROR_TEXT
    text, _ = await anyio.to_thread.run_sync(backend.search, query, max(1, min(top_k, 10)), limiter=limiter)
    return text


@mcp.tool()
async def fetch_page(url: str, max_chars: int = 4000) -> str:
    """Download a web page (e.g. a URL from a search snippet) and return its main text, truncated to max_chars."""
    import trafilatura

    try:
        async with httpx.AsyncClient(timeout=15, follow_redirects=True,
                                     headers={"User-Agent": "Mozilla/5.0 (search-agent research prototype)"}) as c:
            r = await c.get(url)
            r.raise_for_status()
        text = await anyio.to_thread.run_sync(lambda: trafilatura.extract(r.text, include_comments=False) or "")
    except Exception as e:
        return f"Failed to fetch {url}: {type(e).__name__}: {str(e)[:200]}"
    if not text.strip():
        return f"No readable text found at {url}."
    return text[:max_chars] + ("...(truncated)" if len(text) > max_chars else "")


@mcp.custom_route("/stats", methods=["GET"])
async def stats(_: Request) -> JSONResponse:
    return JSONResponse({**backend.stats, "fault_rate": args.fault_rate, "fault_mode": args.fault_mode})


if __name__ == "__main__":
    mcp.run(transport=args.transport)
