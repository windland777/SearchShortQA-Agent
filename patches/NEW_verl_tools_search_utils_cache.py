"""[SSQA-PATCH] sqlite cache for search results, shared by all threads/processes on this machine."""
import os
import sqlite3
import threading
import time

_lock = threading.Lock()
_conn = None
_stats = {"hit": 0, "miss": 0}


def _key(query, top_k):
    return f"{top_k}\x00{' '.join(query.strip().lower().split())}"


def _db():
    global _conn
    path = os.getenv("SEARCH_CACHE_PATH")
    if not path:
        return None
    if _conn is None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        _conn = sqlite3.connect(path, timeout=60, check_same_thread=False)
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.execute("CREATE TABLE IF NOT EXISTS search (key TEXT PRIMARY KEY, query TEXT, result TEXT, ts REAL)")
        _conn.commit()
    return _conn


def get(query, top_k):
    with _lock:
        db = _db()
        if db is None:
            return None
        row = db.execute("SELECT result FROM search WHERE key=?", (_key(query, top_k),)).fetchone()
        _stats["hit" if row else "miss"] += 1
        n = _stats["hit"] + _stats["miss"]
        if n % 500 == 0:
            print(f"[search-cache] {n} lookups, hit rate {_stats['hit'] / n:.1%}", flush=True)
    return row[0] if row else None


def put(query, top_k, result):
    with _lock:
        db = _db()
        if db is not None and "</snippet>" in result:
            db.execute("INSERT OR REPLACE INTO search VALUES (?,?,?,?)", (_key(query, top_k), query, result, time.time()))
            db.commit()
