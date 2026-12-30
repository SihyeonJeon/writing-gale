"""
Tools the research model can call. Each is plain code or an ordinary API, not a language model, so the
only model in the pipeline is the open-weight one.

  web_search   a web search API (SEARCH_PROVIDER: brave, tavily, keenable, or gdelt for keyless news search)
  read_page    fetch a page and return its visible text (Internet Archive copy if the site refuses)
  x_search     recent posts on X through the official API (each returned post is billed by X); only with X_SEARCH=1

More (reverse image search, video frames and transcript) plug in through register(). available() is
what the model is offered: a tool whose service is not configured is left out, not offered to fail.
"""

import html
import os
import threading
import time
import re
from dataclasses import dataclass
from typing import Callable, Dict, List

import requests

UA = "Mozilla/5.0 (compatible; note-writer/1.0)"
URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+")


@dataclass
class Tool:
    name: str
    description: str
    parameters: Dict
    fn: Callable[..., Dict]
    ready: Callable[[], bool] = lambda: True

    def spec(self) -> Dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


REGISTRY: Dict[str, Tool] = {}


class SearchUnavailable(RuntimeError):
    """The search provider refuses the key or the quota is used up. Research without search finds no
    sources, so the post is left for a later run instead of being written off as unverifiable."""


def register(name: str, description: str, properties: Dict, required: List[str], ready: Callable[[], bool] = lambda: True):
    def deco(fn):
        REGISTRY[name] = Tool(name, description, {"type": "object", "properties": properties, "required": required}, fn, ready)
        return fn
    return deco


def available() -> Dict[str, Tool]:
    return {name: tool for name, tool in REGISTRY.items() if tool.ready()}


def urls_in(result) -> List[str]:
    return list(dict.fromkeys(URL_RE.findall(str(result))))


def _text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|noscript)\b.*?</\1>", " ", raw)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"(?s)<[^>]+>", " ", raw))).strip()


_pages: Dict[str, tuple] = {}  # url -> (text, where it was read from); one fetch per page per process


def _page(url: str) -> tuple:
    """Visible text of a page, from the site or, if it refuses, from the Internet Archive's copy."""
    if url in _pages:
        return _pages[url]

    def get(u):
        for attempt in range(2):  # the archive drops connections when asked quickly
            try:
                r = requests.get(u, timeout=20, headers={"User-Agent": UA})
                if "charset" not in r.headers.get("Content-Type", "").lower():
                    r.encoding = "utf-8"  # the default guess (Latin-1) garbles dashes and currency signs
                return _text(r.text) if r.status_code == 200 and "html" in r.headers.get("Content-Type", "") else ""
            except requests.RequestException:
                time.sleep(2)
        return ""
    text, source = get(url), url
    if len(text) < 500:
        for attempt in range(2):
            try:
                snap = (requests.get("https://archive.org/wayback/available", params={"url": url}, timeout=20).json().get("archived_snapshots") or {}).get("closest") or {}
                if snap.get("available"):
                    text, source = get(snap["url"].replace("http://", "https://", 1)), "archive copy of " + url
                break
            except (requests.RequestException, ValueError):
                time.sleep(2)
    if len(text) >= 200:  # a failed read is not remembered: the next try may get through
        _pages[url] = (text, source)
    return text, source


@register("read_page", "Fetch a web page and return its visible text. Use it to confirm what a source actually says before citing it.",
          {"url": {"type": "string"}, "find": {"type": "string", "description": "Optional word or phrase; the text around its first match is returned"}}, ["url"])
def read_page(url: str, find: str = "") -> Dict:
    text, source = _page(url)
    if len(text) < 200:
        return {"url": url, "error": "page could not be read"}
    i = text.lower().find(find.lower()) if find else -1
    start = max(0, i - 1500) if i >= 0 else 0
    return {"url": url, "read_from": source, "text": text[start : start + 4000], "found": (i >= 0) if find else None}


@register("web_search", "Search the web. Returns titles, URLs and snippets. Read a page before citing it. A post gets 5 searches.",
          {"query": {"type": "string"}}, ["query"], ready=lambda: os.getenv("SEARCH_PROVIDER") in ("gdelt", "keenable") or bool(os.getenv({"brave": "BRAVE_API_KEY", "tavily": "TAVILY_API_KEY"}.get(os.getenv("SEARCH_PROVIDER", ""), "-"))))
def web_search(query: str) -> Dict:
    provider = os.getenv("SEARCH_PROVIDER", "")
    if provider == "gdelt":
        return _gdelt(query)
    if provider == "brave":
        r = requests.get("https://api.search.brave.com/res/v1/web/search", params={"q": query, "count": 8},
                         headers={"X-Subscription-Token": os.environ["BRAVE_API_KEY"], "Accept": "application/json"}, timeout=20)
        if r.status_code in (401, 402, 403):
            raise SearchUnavailable(f"web search is unavailable (HTTP {r.status_code}): {r.text[:200]}")
        r.raise_for_status()
        items = (r.json().get("web") or {}).get("results", [])
        return {"results": [{"title": i.get("title"), "url": i.get("url"), "snippet": _text(i.get("description") or ""), "date": i.get("age")} for i in items]}
    if provider == "tavily":
        r = requests.post("https://api.tavily.com/search", json={"query": query, "max_results": 8},
                          headers={"Authorization": "Bearer " + os.environ["TAVILY_API_KEY"]}, timeout=30)
        if r.status_code in (401, 402, 432, 433):  # key refused or plan quota used up
            raise SearchUnavailable(f"web search is unavailable (HTTP {r.status_code}): {r.text[:200]}")
        r.raise_for_status()
        return {"results": [{"title": i.get("title"), "url": i.get("url"), "snippet": _text(i.get("content") or "")[:400], "date": i.get("published_date")}
                            for i in r.json().get("results", [])]}
    if provider == "keenable":  # works without a key (rate-limited per IP); a key raises the limit
        key = os.getenv("KEENABLE_API_KEY")
        r = requests.post("https://api.keenable.ai/v1/search" + ("" if key else "/public"), json={"query": query, "max_results": 8},
                          headers={"X-Keenable-Title": "community-note-writer", **({"Authorization": "Bearer " + key} if key else {})}, timeout=30)
        if r.status_code == 403 and "Upstream forbidden" in r.text:  # this query only; other searches still work
            return {"error": "the search engine refused this query"}
        if r.status_code in (401, 402, 403, 429):
            raise SearchUnavailable(f"web search is unavailable (HTTP {r.status_code}): {r.text[:200]}")
        r.raise_for_status()
        return {"results": [{"title": i.get("title"), "url": i.get("url"), "snippet": _text(i.get("snippet") or i.get("description") or "")[:600],
                             "date": (i.get("published_at") or "")[:10]} for i in r.json().get("results", [])]}
    return {"error": "no web search provider is configured"}


# What the post being researched carries; set per post by loop.start_post. The fact-check search is offered only for
# posts with a photo or video: there it named AI-generated media more often with fewer contradicting notes (120 media
# posts), while on text-only posts it came with more contradicting notes in two runs.
POST = threading.local()


# Fact-checking sites whose citing notes were rarely rated Not Helpful in the public data (English notes,
# 2026-07..11): each cited by 80+ notes, at most 1 Not Helpful per 100 notes, 95%+ Helpful among decided ones.
FACT_CHECK_SITES = [
    "snopes.com", "leadstories.com", "afp.com", "politifact.com", "factcheck.org", "fullfact.org",
    "reuters.com/fact-check", "factly.in", "factcrescendo.com", "boomlive.in", "maldita.es", "misbar.com",
    "boatos.org", "altnews.in", "factcheckcenter.jp", "africacheck.org", "newschecker.in", "newtral.es",
]


@register("fact_check_search", "Search published fact-checks (Snopes, AFP, Reuters Fact Check, PolitiFact, Full Fact, Maldita and others) "
          "for a claim, in any language. Returns titles, URLs and snippets.",
          {"query": {"type": "string", "description": "the claim or its key names and words"}}, ["query"],
          ready=lambda: REGISTRY["web_search"].ready() and getattr(POST, "media", False))
def fact_check_search(query: str) -> Dict:
    return web_search(query + " " + " OR ".join("site:" + d for d in FACT_CHECK_SITES))


_gdelt_last = [0.0]


def _gdelt(query: str) -> Dict:
    """News articles from the last three months (GDELT DOC API: no key, about one request per 5 seconds).
    Titles only, so the page has to be read before it is relied on."""
    text = ""
    for _ in range(2):
        wait = _gdelt_last[0] + 8 - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        try:
            r = requests.get("https://api.gdeltproject.org/api/v2/doc/doc", timeout=40, params={
                "query": query + " sourcelang:english", "mode": "artlist", "format": "json", "maxrecords": 10, "sort": "hybridrel"})
        finally:
            _gdelt_last[0] = time.monotonic()
        text = r.text.strip()
        if text.startswith("{"):
            items = r.json().get("articles", [])
            return {"results": [{"title": i.get("title"), "url": i.get("url"), "site": i.get("domain"), "date": (i.get("seendate") or "")[:8]} for i in items]}
        if "limit requests" not in text:  # a query it cannot parse is answered in plain text
            break
    return {"error": text[:200] or f"HTTP {r.status_code}"}
@register("x_search", "Search posts on X from the last 7 days (official API). Use sparingly: for the original of a clip or quote, or what an official account posted.",
          {"query": {"type": "string", "description": "X search syntax, e.g. from:nasa moon"}}, ["query"],
          # Off: xurl's OAuth 1.0a signature is refused (401) for any query with a space or colon, so all 138 calls failed.
          ready=lambda: os.getenv("X_SEARCH") == "1")
def x_search(query: str) -> Dict:
    from urllib.parse import quote

    from cnapi.xurl_util import run_xurl

    resp = run_xurl(["xurl", f"/2/tweets/search/recent?query={quote(query + ' -is:retweet')}&max_results=10&tweet.fields=created_at,author_id,public_metrics"])
    return {"results": [
        {"url": f"https://x.com/i/status/{t['id']}", "created_at": t.get("created_at"), "text": t.get("text"),
         "likes": (t.get("public_metrics") or {}).get("like_count")} for t in resp.get("data", [])
    ]}
