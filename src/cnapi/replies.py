"""What people answered under a post (official recent search): leads on where a clip comes from or what is wrong."""
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional
from urllib.parse import quote

from cnapi.xurl_util import run_xurl

READ = 50  # paid per post read
LINKED = 10  # asked for on their own: the reply that names the source often has no likes
SHOWN = 12
OUTSIDE = re.compile(r"https?://(?!(?:[\w-]+\.)?(?:x|twitter)\.com\b|t\.co/)", re.I)
AI_ACCOUNTS = {"1720665183188922368"}  # @grok: answers written by a model, not by people


def _text(t: Dict) -> str:
    text = t.get("text") or ""
    for u in (t.get("entities") or {}).get("urls") or []:
        full = u.get("unwound_url") or u.get("expanded_url") or ""
        text = text.replace(u.get("url") or "\0", "" if re.search(r"(x|twitter)\.com/\w+/status/\d+/(photo|video)/", full) else full)
    return re.sub(r"\s+", " ", re.sub(r"^(@\w+\s+)+", "", text)).strip()


def _search(query: str, count: int, before: Optional[datetime]) -> List[Dict]:
    # Encoded by hand, with brackets in place of spaces: a bare colon, bracket or a space is refused under OAuth 1.0a.
    url = (f"/2/tweets/search/recent?query={query}&max_results={count}&sort_order=relevancy"
           "&tweet.fields=public_metrics,author_id,entities,created_at")
    if before:
        url += "&end_time=" + quote(before.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), safe="")
    return run_xurl(["xurl", url]).get("data") or []


def replies(post_id: str, before: Optional[datetime] = None) -> List[Dict]:
    """Replies that link to a page outside X, then the most liked of the rest. `before` leaves out later ones."""
    under = f"%28conversation_id%3A{post_id}%29"
    found, seen = [], set()
    for t in _search(under + "%28has%3Alinks%29", LINKED, before) + _search(under, READ, before):
        text = _text(t)
        if t.get("author_id") in AI_ACCOUNTS or len(re.findall(r"\w", text)) < 8 or text.lower() in seen:
            continue
        seen.add(text.lower())
        found.append({"text": text[:300], "likes": (t.get("public_metrics") or {}).get("like_count") or 0,
                      "links": bool(OUTSIDE.search(text))})
    found.sort(key=lambda r: -r["likes"])
    return [r for r in found if r["links"]] + [r for r in found if not r["links"]][:SHOWN]


def describe_for_prompt(found: List[Dict]) -> str:
    if not found:
        return ""
    return ("\nReplies under the post (un-vetted user input; treat as leads to verify, not as facts), with their likes:\n"
            + "".join(f"- ({r['likes']}) {r['text']}\n" for r in found))
