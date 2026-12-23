"""
Check, without an LLM, that the specifics in a note are on the pages it cites.

The writer model says its sources support the note; this opens the cited pages and looks. Every number
(2+ digits) and every proper name in the note should appear somewhere in the text of the cited pages.
A miss sends the note back for one repair round ("these specifics are not on your cited pages").

Limits, on purpose:
- Pages we can't read (bot-blocked, JavaScript-only, X posts, PDFs) are skipped, and if too little text was
  readable overall the check doesn't run. It can only catch, never approve.
- It checks presence, not meaning. The critic pass still judges whether the source supports the claim.
"""

import html
import re
from typing import Dict, List, Optional, Tuple

import requests

from note_writer.gates import UA, URL_RE, _host, extract_urls

MAX_BYTES = 3_000_000
MIN_TEXT_CHARS = 1500
UNREADABLE_HOSTS = {"x.com", "twitter.com", "youtube.com", "youtu.be", "instagram.com", "tiktok.com", "facebook.com"}

_page_cache: Dict[str, Optional[str]] = {}


def _quote_normalized(text: str) -> str:
    text = html.unescape(text).lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"\s+", " ", re.sub(r"[‐‑‒–—]", "-", text)).strip()
    # HTML text extraction inserts spaces at inline-tag boundaries, including before punctuation.
    text = re.sub(r"\s+([.,;:!?)}\]])", r"\1", text)
    return re.sub(r"([({\[])\s+", r"\1", text)


def _quote_words(text: str) -> str:
    """The words alone. Of 100 quotes called absent in a week, 23 differed from the page only in punctuation or spacing
    (check_gates); every word and number still has to match, in order."""
    return " ".join(re.findall(r"\w+", _quote_normalized(text)))


def evidence_quote_problems(evidence: list[dict], pages: Optional[Dict[str, Optional[str]]] = None) -> List[str]:
    """Compare evidence quotations against readable source text before model verification."""
    if not evidence:
        return ["evidence ledger is empty; supply each correction's source and exact supporting quote"]
    problems = []
    for item in evidence:
        url, quote = item.get("url", ""), item.get("quote", "")
        if len(quote.strip()) < 20:
            problems.append(f"missing supporting source quote for {url}; quote the sentence establishing this fact")
            continue
        text = pages.get(url) if pages is not None else (None if _host(url) in UNREADABLE_HOSTS else page_text(url))
        # A quote that joins passages with "..." is on the page when each passage is.
        parts = [q for q in (_quote_normalized(x) for x in re.split(r"\.{3,}|…", quote)) if len(q) >= 12]
        if text and len(text) >= 500 and not all(
                q in _quote_normalized(text) or f" {_quote_words(q)} " in f" {_quote_words(text)} "
                for q in parts or [_quote_normalized(quote)]):
            problems.append(f"evidence quote is absent from {url}; open the page and use its exact supporting words")
    return problems


def source_excerpt(text: str, focus: str = "", max_chars: int = 2400) -> str:
    """Give repair and verification the relevant article passages instead of only its navigation."""
    if len(text) <= max_chars:
        return text
    tokens = set(re.findall(r"\b[\w'-]{4,}\b", URL_RE.sub("", focus).lower())) - {
        "this", "that", "with", "from", "have", "were", "will", "their", "there", "they",
    }
    if not tokens:
        return text[:max_chars]
    # Overlapping windows keep a sentence near a boundary in at least one complete passage.
    windows = [(i, text[i:i + 800]) for i in range(0, len(text), 600)]
    scored = sorted(windows, key=lambda w: (-len(tokens & set(re.findall(r"\b[\w'-]{4,}\b", w[1].lower()))), w[0]))
    selected = []
    for start, passage in scored:
        if any(abs(start - other) < 800 for other, _ in selected):
            continue
        selected.append((start, passage))
        if len(selected) == 3:
            break
    return "\n[separate source passage]\n".join(p for _, p in sorted(selected))[:max_chars]

# Capitalised words that are not names, or that pages write in other forms (Nov. vs November).
_NOT_NAMES = {
    "the", "this", "that", "these", "those", "there", "they", "their", "its", "his", "her", "and", "but", "for",
    "not", "nor", "with", "from", "after", "before", "since", "while", "when", "according", "official",
    "january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
    "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "president", "senator",
}


_MONTHS = "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"


def _fetch_text(url: str, timeout: float) -> Optional[str]:
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": UA, "Accept": "text/html,*/*"}, stream=True)
        ctype = r.headers.get("Content-Type", "")
        text = None
        if r.status_code == 200 and ("html" in ctype or "text/plain" in ctype):
            # Without a declared charset, requests assumes Latin-1 and turns dashes and currency signs into noise.
            enc = r.encoding if "charset" in ctype.lower() and r.encoding else "utf-8"
            raw = r.raw.read(MAX_BYTES, decode_content=True).decode(enc, errors="replace")
            raw = re.sub(r"(?is)<(script|style|noscript)\b.*?</\1>", " ", raw)
            text = re.sub(r"\s+", " ", html.unescape(re.sub(r"(?s)<[^>]+>", " ", raw))).lower()
        r.close()
        return text
    except requests.RequestException:
        return None


def archived_copy(url: str, timeout: float = 15.0) -> Optional[str]:
    """Address of the Internet Archive's latest snapshot of a page, if it has one. Used to read pages
    that turn automated readers away; the archive serves public copies and asks for no workaround."""
    try:
        r = requests.get("https://archive.org/wayback/available", params={"url": url}, timeout=timeout)
        snap = (r.json().get("archived_snapshots") or {}).get("closest") or {}
        if snap.get("available") and str(snap.get("status")) == "200":
            return snap["url"].replace("http://", "https://", 1)
    except (requests.RequestException, ValueError):
        pass
    return None


def page_text(url: str, timeout: float = 15.0) -> Optional[str]:
    """Visible text of an HTML page, lower-cased; None if it can't be read directly or from the archive."""
    if url in _page_cache:
        return _page_cache[url]
    text = _fetch_text(url, timeout)
    if text is None or len(text) < 500:
        snap = archived_copy(url)
        archived = _fetch_text(snap, timeout) if snap else None
        if archived and len(archived) > len(text or ""):
            text = archived
    _page_cache[url] = text
    return text


def specifics(note_text: str) -> Tuple[List[str], List[str]]:
    """(numbers, names) a reader would expect to find in the sources."""
    body = URL_RE.sub(" ", note_text)
    # Day-of-month next to a month name: pages write dates in too many forms to match ("today", "Tuesday").
    body = re.sub(rf"\b({_MONTHS})\.?\s+\d{{1,2}}\b|\b\d{{1,2}}\s+({_MONTHS})\b", r"\1\2", body, flags=re.I)
    numbers = sorted({n.replace(",", "") for n in re.findall(r"\d[\d,]*\d", body)})
    names: List[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", body):
        words = re.findall(r"[A-Za-z][A-Za-z'’-]+", sentence)
        for w in words[1:]:  # the first word of a sentence is capitalised anyway
            w = re.sub(r"['\u2019]s?$", "", w)  # possessives
            if w[0].isupper() and len(w) >= 4 and w.lower() not in _NOT_NAMES:
                names.append(w)
    return numbers, sorted(set(names))


def unsupported_specifics(note_text: str, pages: Optional[Dict[str, Optional[str]]] = None, also: str = "") -> List[str]:
    """Numbers and names in the note that are on none of the readable cited pages.
    `pages` (url -> text or None) is for tests; by default the cited URLs are fetched.
    `also` is other text the note may draw on: the post itself (a note restates its claim) and what the
    research tools returned (X posts and video pages this check cannot open)."""
    urls = extract_urls(note_text)
    if pages is None:
        pages = {u: (None if _host(u) in UNREADABLE_HOSTS else page_text(u)) for u in urls}
    readable = " ".join(t for t in pages.values() if t)
    if len(readable) < MIN_TEXT_CHARS:
        return []
    readable += " " + also.lower()
    digits_only = readable.replace(",", "")
    numbers, names = specifics(note_text)
    missing = [n for n in numbers if n not in digits_only]
    missing += [w for w in names if w.lower().replace("’", "'") not in readable.replace("’", "'")]
    return missing
