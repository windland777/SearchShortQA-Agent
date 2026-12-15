"""Parse short answers, citations and the search protocol shared with training."""
import re

FALLBACK_TEXT = "Cannot determine an answer based on the available information"
SNIPPET_ID_RE = re.compile(r'<snippet id=["“”]?([A-Za-z0-9_]+)')
CITE_RE = re.compile(r'<cite id=["“”]?([^>"“”]+)["“”]?\s*>')


def extract_answer(response: str) -> str | None:
    """Text inside the first <answer>...</answer> block, before its first <cite>; None if there is no block.
    (Same as the SSQA reward's extract_pred.)"""
    m = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
    if not m:
        return None
    content = m.group(1).strip()
    c = re.search(r"<cite[^>]*>", content)
    return (content[:c.start()] if c else content).strip()


def is_fallback(response: str) -> bool:
    return FALLBACK_TEXT in response


def citation_stats(response: str) -> tuple[bool, bool]:
    """(has_cite, all cited ids appear in this trajectory's tool outputs)."""
    m = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
    if not m:
        return False, False
    cited = [x for c in CITE_RE.findall(m.group(1)) for x in re.split(r"[,\s]+", c) if x]
    if not cited:
        return False, False
    seen = set(SNIPPET_ID_RE.findall(response))
    return True, all(x in seen for x in cited)


_MARKERS = re.compile(r"<(/?)(think|tool_response|answer|google_search)>")

def tag_format_ok(text: str) -> float:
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
