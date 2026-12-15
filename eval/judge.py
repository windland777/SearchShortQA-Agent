"""SimpleQA-style grader (A correct / B incorrect / C not attempted) with DeepSeek, identical to the SearchShortQA reward's
judge (same template, same cache key), so verdicts cached during SSQA training/eval are reused for identical answers.

Cost control: the caller passes `max_cost_cny`; the judge estimates cost from token usage and stops calling the API
(verdict None) once the cap is reached. Never retries a 402 (out of balance).
"""
import concurrent.futures
import hashlib
import os
import re
import sqlite3
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = open(os.path.join(HERE, "grader_template.txt"), encoding="utf-8").read()
PRICE_HIT, PRICE_MISS, PRICE_OUT = 0.2, 2.0, 3.0      # CNY per 1M tokens (deepseek-flash)


class Judge:
    def __init__(self, cache_path: str, model: str = "deepseek-flash", api_key_file: str = "~/.secrets/deepseek_key",
                 max_cost_cny: float = 1.0, workers: int = 16):
        self.model, self.max_cost, self.workers = model, max_cost_cny, workers
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(cache_path, timeout=60, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("CREATE TABLE IF NOT EXISTS verdict (key TEXT PRIMARY KEY, verdict TEXT, ts REAL)")
        self.conn.commit()
        self.api_key_file = os.path.expanduser(api_key_file)
        self._client = None
        self.usage = {"api_calls": 0, "cache_hits": 0, "prompt": 0, "cached": 0, "completion": 0, "skipped_budget": 0,
                      "failures": 0}

    @property
    def cost(self) -> float:
        u = self.usage
        return (u["cached"] * PRICE_HIT + (u["prompt"] - u["cached"]) * PRICE_MISS + u["completion"] * PRICE_OUT) / 1e6

    def key(self, question: str, target: str, pred: str) -> str:
        return hashlib.sha1(f"{self.model}\x00{question}\x00{target}\x00{pred}".encode()).hexdigest()

    def cached(self, question: str, target: str, pred: str) -> str | None:
        with self.lock:
            row = self.conn.execute("SELECT verdict FROM verdict WHERE key=?", (self.key(question, target, pred),)).fetchone()
        return row[0] if row else None

    def _client_(self):
        if self._client is None:
            import openai
            self._client = openai.OpenAI(base_url="https://api.deepseek.com", timeout=60, max_retries=0,
                                         api_key=open(self.api_key_file, encoding="utf-8-sig").read().strip())
        return self._client

    def grade(self, question: str, target: str, pred: str | None) -> str | None:
        if not pred:
            return "C"
        hit = self.cached(question, target, pred)
        if hit:
            with self.lock:
                self.usage["cache_hits"] += 1
            return hit
        with self.lock:
            if self.cost >= self.max_cost:
                self.usage["skipped_budget"] += 1
                return None
        prompt = TEMPLATE.format(question=question, target=target, predicted_answer=pred)
        for attempt in range(5):
            try:
                r = self._client_().chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": prompt}], temperature=0.0, max_tokens=4,
                    extra_body={"thinking": {"type": "disabled"}})
                u = r.usage
                with self.lock:
                    self.usage["api_calls"] += 1
                    self.usage["prompt"] += u.prompt_tokens or 0
                    self.usage["completion"] += u.completion_tokens or 0
                    self.usage["cached"] += getattr(u, "prompt_cache_hit_tokens", 0) or 0
                m = re.search(r"[ABC]", r.choices[0].message.content or "")
                if m:
                    with self.lock:
                        self.conn.execute("INSERT OR REPLACE INTO verdict VALUES (?,?,?)",
                                          (self.key(question, target, pred), m.group(0), time.time()))
                        self.conn.commit()
                    return m.group(0)
            except Exception as e:
                if "402" in str(e) or "Insufficient Balance" in str(e):
                    break
            time.sleep(min(2 ** attempt, 20))
        with self.lock:
            self.usage["failures"] += 1
        return None

    def grade_many(self, items: list[tuple[str, str, str | None]]) -> list[str | None]:
        with concurrent.futures.ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(lambda x: self.grade(*x), items))
