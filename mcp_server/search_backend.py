"""Web search backend behind the MCP server.

Keeps the exact tool-output format the SearchShortQA model was trained on (verl/tools/search_utils in the SSQA repo):
snippets `<snippet id=S_xxxxxxx>` with Title / URL / Text, and the same error string on failure. Results are cached in
sqlite with the training-time key, so the cache built during RL/eval is reused (same snippets for the same query).

Fault injection (for robustness tests) is applied BEFORE the cache, so cached queries can fail too:
  fault_rate  probability that a call fails
  fault_mode  error   -> returns ERROR_TEXT immediately (what the training-time tool returned on failure)
              timeout -> sleeps `timeout` seconds, then returns ERROR_TEXT
"""
import os
import random
import sqlite3
import threading
import time
import uuid

ERROR_TEXT = "Google search encountered an error and was unable to extract valid information."
_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def snippet_id() -> str:
    """'S_' + 7 base-62 chars from a uuid4 (same as training)."""
    u, out = uuid.uuid4().int, []
    for _ in range(7):
        u, r = divmod(u, 62)
        out.append(_ALPHABET[r])
    return "S_" + "".join(out)


def format_snippets(results: list[dict]) -> str:
    """results: [{"title", "href", "body"}] -> the training-time snippet text."""
    if not results:
        return ERROR_TEXT
    blocks = []
    for item in results:
        if isinstance(item, dict):
            blocks.append(f"<snippet id={snippet_id()}>\nTitle: {item.get('title', '')}\nURL: {item.get('href', '')}\n"
                          f"Text: {item.get('body', '')}\n</snippet>")
    return "\n".join(blocks).strip() or ERROR_TEXT


class SearchCache:
    """sqlite cache shared by threads; key = top_k + normalised query (same as the SSQA cache)."""

    def __init__(self, path: str | None):
        self.lock = threading.Lock()
        self.conn = None
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.conn = sqlite3.connect(path, timeout=60, check_same_thread=False)
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("CREATE TABLE IF NOT EXISTS search (key TEXT PRIMARY KEY, query TEXT, result TEXT, ts REAL)")
            self.conn.commit()

    @staticmethod
    def key(query: str, top_k: int) -> str:
        return f"{top_k}\x00{' '.join(query.strip().lower().split())}"

    def get(self, query: str, top_k: int) -> str | None:
        if not self.conn:
            return None
        with self.lock:
            row = self.conn.execute("SELECT result FROM search WHERE key=?", (self.key(query, top_k),)).fetchone()
        return row[0] if row else None

    def put(self, query: str, top_k: int, result: str) -> None:
        if self.conn and "</snippet>" in result:
            with self.lock:
                self.conn.execute("INSERT OR REPLACE INTO search VALUES (?,?,?,?)",
                                  (self.key(query, top_k), query, result, time.time()))
                self.conn.commit()


class SearchBackend:
    def __init__(self, cache_path: str | None = None, backend: str = "yandex", timeout: float = 20, retries: int = 6,
                 fault_rate: float = 0.0, fault_mode: str = "error", seed: int | None = None):
        self.cache = SearchCache(cache_path)
        self.backend, self.timeout, self.retries = backend, timeout, retries
        self.fault_rate, self.fault_mode = fault_rate, fault_mode
        self.rng = random.Random(seed)
        self.stats = {"calls": 0, "cache_hits": 0, "live_ok": 0, "live_fail": 0, "injected_faults": 0}
        self._lock = threading.Lock()

    def _count(self, k: str) -> None:
        with self._lock:
            self.stats[k] += 1

    def _live(self, query: str, top_k: int) -> list[dict]:
        from ddgs import DDGS

        # Live failures are mostly transient (rate limiting under ~30 parallel queries): retry with growing waits.
        # (The training-time tool retried up to 5 x 5 times; 3 attempts here left ~13% of live queries failed.)
        for attempt in range(self.retries):
            try:
                with DDGS(timeout=int(self.timeout)) as d:
                    res = d.text(query, region="us-en", safesearch="moderate", max_results=top_k, timelimit=None,
                                 backend=self.backend)
                if res:
                    return list(res)[:top_k]
            except Exception:
                pass
            time.sleep(min(1.5 * (attempt + 1), 6) + random.random())   # jitter (not the fault-injection rng)
        return []

    def search(self, query: str, top_k: int = 5) -> tuple[str, dict]:
        """Returns (text, meta). meta: source = cache | live | fault | error, latency_s."""
        t0 = time.time()
        self._count("calls")
        with self._lock:
            fault = self.fault_rate > 0 and self.rng.random() < self.fault_rate
        if fault:
            self._count("injected_faults")
            if self.fault_mode == "timeout":
                time.sleep(self.timeout)
            return ERROR_TEXT, {"source": "fault", "latency_s": time.time() - t0}
        cached = self.cache.get(query, top_k)
        if cached is not None:
            self._count("cache_hits")
            return cached, {"source": "cache", "latency_s": time.time() - t0}
        results = self._live(query, top_k)
        if results:
            text = format_snippets(results)
            self.cache.put(query, top_k, text)
            self._count("live_ok")
            return text, {"source": "live", "latency_s": time.time() - t0}
        self._count("live_fail")
        return ERROR_TEXT, {"source": "error", "latency_s": time.time() - t0}
