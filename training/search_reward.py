"""Batch scoring for multi-turn retrieval with a cached answer judge."""
import concurrent.futures
import hashlib
import os
import re
import sqlite3
import threading
import time
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
_template = os.path.join(HERE, "data", "grader_template.txt")
if not os.path.isfile(_template):
    _template = os.path.join(HERE, "..", "eval", "grader_template.txt")
with open(_template, encoding="utf-8") as _stream:
    GRADER_TEMPLATE = _stream.read()
W_ACC, W_FORMAT, W_SEARCH = 0.6, 0.3, 0.1
FALLBACK_TEXT = "Cannot determine an answer based on the available information"


_MARKERS = re.compile(r"<(/?)(think|tool_response|answer|google_search)>")

def calculate_format_reward(text: str) -> float:
    """Validate a sequence of non-nested protocol blocks."""
    content = text.strip()
    blocks = []
    current = None
    for marker in _MARKERS.finditer(content):
        closing, name = marker.groups()
        if closing:
            if current != name:
                return 0.0
            blocks.append(name)
            current = None
        elif current is None:
            current = name
        else:
            return 0.0
    if current or not blocks or blocks[0] != "think" or blocks[-1] != "answer":
        return 0.0
    if not content.startswith("<think>") or not content.endswith("</answer>"):
        return 0.0
    if "google_search" not in blocks or blocks.count("answer") != 1:
        return 0.0
    return 0.5 if FALLBACK_TEXT in content else 1.0


def calculate_search_reward(text, max_searches=5):
    """Count search turns that produced a snippet in the tool reply."""
    if not isinstance(text, str) or max_searches <= 0:
        return 0.0, 0
    count = 0
    for block in text.split("<google_search>")[1:]:
        _, separator, tail = block.partition("</google_search>")
        if separator and re.match(r"\s*user\s*<tool_response>", tail):
            reply, end, _ = tail.partition("</tool_response>")
            count += int(bool(end) and "</snippet>" in reply)
    return min(1.0, count / max_searches), count


def extract_pred(response):
    _, start, rest = response.partition("<answer>")
    answer, end, _ = rest.partition("</answer>")
    return answer.partition("<cite")[0].strip() if start and end else None


SNIPPET_ID_RE = re.compile(r'<snippet id=["“”]?([A-Za-z0-9_]+)')
CITE_RE = re.compile(r'<cite id=["“”]?([^>"“”]+)["“”]?\s*>')


def citation_stats(response):
    """(has_cite, all_cited_ids_exist): cited ids must appear in this trajectory's tool responses."""
    m = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL)
    if not m:
        return 0.0, 0.0
    cited = [x for c in CITE_RE.findall(m.group(1)) for x in re.split(r"[,\s]+", c) if x]
    if not cited:
        return 0.0, 0.0
    seen = set(SNIPPET_ID_RE.findall(response))
    return 1.0, float(all(x in seen for x in cited))


# ------------------------------------------------------------------ judge
def _norm(s):
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"\b(the|a|an)\b", " ", s)
    s = re.sub(r"[^\w一-鿿]+", " ", s)
    return " ".join(s.split())


def rule_judge(question, target, pred):
    p = _norm(pred)
    if not p:
        return "C"
    golds = [_norm(g) for g in re.split(r"\s*/\s*", target) if _norm(g)]
    return "A" if any(g in p or (len(p) >= 2 and p in g) for g in golds) else "B"


class _Cache:
    def __init__(self, path):
        self.lock = threading.Lock()
        self.conn = None
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.conn = sqlite3.connect(path, timeout=60, check_same_thread=False)
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("CREATE TABLE IF NOT EXISTS verdict (key TEXT PRIMARY KEY, verdict TEXT, ts REAL)")
            self.conn.commit()

    def get(self, key):
        if not self.conn:
            return None
        with self.lock:
            row = self.conn.execute("SELECT verdict FROM verdict WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key, verdict):
        if self.conn:
            with self.lock:
                self.conn.execute("INSERT OR REPLACE INTO verdict VALUES (?,?,?)", (key, verdict, time.time()))
                self.conn.commit()


_client, _cache, _init_lock = None, None, threading.Lock()


def _init():
    global _client, _cache
    with _init_lock:
        if _cache is None:
            _cache = _Cache(os.getenv("JUDGE_CACHE_PATH"))
        if _client is None and os.getenv("JUDGE_MODE", "llm") == "llm":
            import openai

            key_file = os.path.expanduser(os.getenv("JUDGE_API_KEY_FILE", "~/.secrets/deepseek_key"))
            api_key = open(key_file, encoding="utf-8-sig").read().strip()  # utf-8-sig: tolerate a BOM (PowerShell pipes add one)
            _client = openai.OpenAI(base_url=os.getenv("JUDGE_API_BASE", "https://api.deepseek.com"),
                                    api_key=api_key, timeout=60, max_retries=0)


USAGE = {"calls": 0, "cache_hits_local": 0, "prompt": 0, "prompt_cached": 0, "completion": 0}
_usage_lock = threading.Lock()


def llm_judge(question, target, pred):
    """Returns 'A' | 'B' | 'C', or None if the API kept failing."""
    model = os.getenv("JUDGE_MODEL", "deepseek-flash")
    key = hashlib.sha1(f"{model}\x00{question}\x00{target}\x00{pred}".encode()).hexdigest()
    hit = _cache.get(key)
    if hit:
        with _usage_lock:
            USAGE["cache_hits_local"] += 1
        return hit
    prompt = GRADER_TEMPLATE.format(question=question, target=target, predicted_answer=pred)
    # DeepSeek V4 models think by default: with max_tokens=4 the whole budget goes to reasoning and `content`
    # comes back EMPTY (every verdict would silently fail -> acc=0). Thinking must be disabled explicitly.
    extra = {} if os.getenv("JUDGE_THINKING") == "on" else {"thinking": {"type": "disabled"}}
    last = ""
    for attempt in range(5):
        try:
            r = _client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                                temperature=0.0, max_tokens=4, extra_body=extra)
            u = r.usage
            with _usage_lock:
                USAGE["calls"] += 1
                if u:
                    USAGE["prompt"] += u.prompt_tokens or 0
                    USAGE["completion"] += u.completion_tokens or 0
                    USAGE["prompt_cached"] += getattr(u, "prompt_cache_hit_tokens", 0) or 0
            last = r.choices[0].message.content or ""
            m = re.search(r"[ABC]", last)
            if m:
                _cache.put(key, m.group(0))
                return m.group(0)
            # empty / unparsable content is a failure, not a verdict: retry
        except Exception as e:  # rate limit / network: back off and retry
            last = f"{type(e).__name__}: {str(e)[:120]}"
        time.sleep(min(2 ** attempt, 20))
    print(f"[judge] giving up after 5 attempts, last={last!r}", flush=True)
    return None


def judge(question, target, pred):
    if os.getenv("JUDGE_MODE", "llm") == "rule":
        return rule_judge(question, target, pred)
    return llm_judge(question, target, pred)


# ------------------------------------------------------------------ verl entry point (batch reward manager)
def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos, **kwargs):
    _init()
    n = len(solution_strs)
    fmt = [calculate_format_reward(s) for s in solution_strs]
    srch = [calculate_search_reward(s) for s in solution_strs]
    preds = [extract_pred(s) for s in solution_strs]
    cites = [citation_stats(s) for s in solution_strs]

    # only well-formed answers are judged (format != 1 zeroes acc anyway) -> saves API calls
    verdicts = [None] * n
    todo = [i for i in range(n) if fmt[i] == 1.0 and preds[i]]
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(kwargs.get("judge_workers", 32))) as ex:
        futs = {ex.submit(judge, (extra_infos[i] or {}).get("query", ""), ground_truths[i], preds[i]): i for i in todo}
        for f in concurrent.futures.as_completed(futs):
            verdicts[futs[f]] = f.result()
    print(f"[reward] judged {len(todo)}/{n} in {time.time() - t0:.1f}s, failures={sum(verdicts[i] is None for i in todo)} "
          f"| judge usage so far {USAGE}", flush=True)

    out = []
    for i in range(n):
        acc = 1.0 if verdicts[i] == "A" else 0.0
        search_r, search_n = srch[i]
        if fmt[i] != 1.0:  # reserve correctness credit for valid answers
            acc, search_r = 0.0, 0.0
        out.append({
            "score": W_ACC * acc + W_FORMAT * fmt[i] + W_SEARCH * search_r,
            "acc": acc,
            "format": fmt[i],
            "search_reward": search_r,
            "search_num": float(search_n),
            "fallback_answer": float(FALLBACK_TEXT in solution_strs[i]),
            "not_attempted": float(verdicts[i] == "C"),
            "judge_fail": float(i in todo and verdicts[i] is None),
            "has_cite": cites[i][0],
            "cite_valid": cites[i][1],
        })
    return out
