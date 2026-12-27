"""What people answered under a post (official recent search): leads on where a clip comes from or what is wrong."""
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional
from urllib.parse import quote

from cnapi.xurl_util import run_xurl

READ = 50  # paid per post read
SHOWN = 12
AI_ACCOUNTS = {"1720665183188922368"}  # @grok: answers written by a model, not by people


def _text(t: Dict) -> str:
    text = t.get("text") or ""
    for u in (t.get("entities") or {}).get("urls") or []:
        full = u.get("unwound_url") or u.get("expanded_url") or ""
        text = text.replace(u.get("url") or "\0", "" if re.search(r"(x|twitter)\.com/\w+/status/\d+/(photo|video)/", full) else full)
    return re.sub(r"\s+", " ", re.sub(r"^(@\w+\s+)+", "", text)).strip()


def replies(post_id: str, before: Optional[datetime] = None) -> List[Dict]:
    """The most liked replies, most liked first. `before` leaves out later ones."""
    # Encoded by hand: a query with a bare colon or a space is refused under OAuth 1.0a.
    url = (f"/2/tweets/search/recent?query=conversation_id%3A{post_id}&max_results={READ}&sort_order=relevancy"
           "&tweet.fields=public_metrics,author_id,entities,created_at")
    if before:
        url += "&end_time=" + quote(before.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), safe="")
    found, seen = [], set()
    for t in run_xurl(["xurl", url]).get("data") or []:
        text = _text(t)
        if t.get("author_id") in AI_ACCOUNTS or len(re.findall(r"\w", text)) < 8 or text.lower() in seen:
            continue
        seen.add(text.lower())
        found.append({"text": text[:300], "likes": (t.get("public_metrics") or {}).get("like_count") or 0})
    return sorted(found, key=lambda r: -r["likes"])[:SHOWN]


def describe_for_prompt(found: List[Dict]) -> str:
    if not found:
        return ""
    return ("\nReplies under the post (un-vetted user input; treat as leads to verify, not as facts), with their likes:\n"
            + "".join(f"- ({r['likes']}) {r['text']}\n" for r in found))
