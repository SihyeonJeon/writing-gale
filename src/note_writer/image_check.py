"""
Before a media note goes out: does the page it links really carry the post's image?

A note that says "this photo is from X" and links a page is only as good as that page. The link is
accepted without a further look when
  - it is an official source (government, military, university, international body), or
  - the reverse image search listed that page as carrying the whole image, not just a similar part.
That applies to one link only: the page the writer itself names as the image's source
(`image_source_url`). Ordinary supporting sources, such as a fact-check article with its own
thumbnail, are not compared. Otherwise the page's lead image (og:image / twitter:image) and the post's image are shown to the
vision model side by side, with search off, and it says whether they are the same picture. For a video said to come
from a YouTube video, frames of the one and stills of the other are compared: a thumbnail alone is one moment, often
not one the post shows.

Only a clear "different" blocks the note, or for a video "cannot_tell" (in 80 pairs tried that answer never came up;
matching the note's own link rose from 25 to 31 of 40 against the thumbnail alone, 1 of 40 wrong pairs passed both ways). A page with no lead image, or one we cannot read, is
reported as "not checked" rather than guessed at.
"""

import html
import re
from typing import List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import requests

from note_writer.gates import UA, _host
from note_writer.llm_util import get_grok_search_json_response

OFFICIAL_SUFFIXES = (".gov", ".mil", ".edu", ".int", ".gov.uk", ".gouv.fr", ".go.jp", ".go.kr", ".gc.ca", ".gov.au")
OFFICIAL_HOSTS = {"europa.eu", "un.org", "who.int", "nasa.gov"}
META_RE = re.compile(
    r"""<meta[^>]+(?:property|name)=["'](?:og:image(?::secure_url)?|twitter:image(?::src)?)["'][^>]*content=["']([^"']+)["']"""
    r"""|<meta[^>]+content=["']([^"']+)["'][^>]+(?:property|name)=["'](?:og:image(?::secure_url)?|twitter:image(?::src)?)["']""",
    re.IGNORECASE,
)

SCHEMA = {
    "type": "object",
    "properties": {
        "relation": {"type": "string", "enum": ["same_image", "same_scene_or_event", "different", "cannot_tell"]},
        "reason": {"type": "string"},
    },
    "required": ["relation", "reason"],
    "additionalProperties": False,
}


def is_official(url: str) -> bool:
    h = _host(url)
    return h in OFFICIAL_HOSTS or any(h == s.lstrip(".") or h.endswith(s) for s in OFFICIAL_SUFFIXES) or any(
        h.endswith("." + o) for o in OFFICIAL_HOSTS
    )


YOUTUBE_RE = re.compile(r"(?:youtube\.com/(?:watch\?(?:.*&)?v=|shorts/)|youtu\.be/)([\w-]{11})")


def youtube_stills(url: str) -> List[str]:
    """The thumbnail and the three stills YouTube keeps from a quarter, half and three quarters into the video."""
    m = YOUTUBE_RE.search(url)
    return [f"https://i.ytimg.com/vi/{m[1]}/{n}.jpg" for n in ("hqdefault", "hq1", "hq2", "hq3")] if m else []


def lead_image(url: str, timeout: float = 15.0) -> Optional[str]:
    """Address of the page's lead image, or None if the page can't be read or declares none."""
    # YouTube serves data centres a page without its picture; the thumbnail has a fixed address.
    if stills := youtube_stills(url):
        return stills[0]
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": UA, "Accept": "text/html,*/*"}, stream=True)
        if r.status_code != 200 or "html" not in r.headers.get("Content-Type", ""):
            return None
        head = r.raw.read(400_000, decode_content=True).decode(r.encoding or "utf-8", errors="replace")
        r.close()
    except requests.RequestException:
        return None
    m = META_RE.search(head)
    if not m:
        return None
    src = html.unescape(m.group(1) or m.group(2)).strip()
    full = urljoin(url, src)
    return full if urlparse(full).scheme in ("http", "https") else None


def needs_check(source_url: str, note_urls: List[str], verified_pages: List[str], has_image: bool) -> bool:
    """True when the writer named a cited page as the image's source and nothing has vouched for it yet."""
    if not source_url or not has_image:
        return False
    u = source_url.rstrip("/")
    if u not in {n.rstrip("/") for n in note_urls}:  # only pages the note actually links
        return False
    return not is_official(u) and u not in {v.rstrip("/") for v in verified_pages}


def compare(post_image_url: str, page_image_url: str) -> Tuple[str, str]:
    prompt = (
        "Two images follow. The first is attached to a social media post. The second is the lead image of a "
        "web page cited as showing where the first image comes from. Compare what they show, ignoring crops, "
        "captions, watermarks, resizing and compression. Answer same_image (the same picture or frame), "
        "same_scene_or_event (clearly the same scene, event or subject from another angle or moment), different, "
        "or cannot_tell (too little to go on, or the second is a logo or generic site image). Reason in one sentence."
    )
    out = get_grok_search_json_response(prompt, SCHEMA, image_urls=[post_image_url, page_image_url], search=False)
    return out["relation"], out["reason"]


def compare_videos(post_frames: List[str], stills: List[str]) -> Tuple[str, str]:
    a, b = len(post_frames), len(stills)
    prompt = (
        f"{a + b} images follow. The first {a} are frames from a video attached to a social media post. The last {b} are "
        "stills from a web video cited as where that video comes from; the stills are from other moments, and the post may "
        "show only a short part of it. Compare the people, clothing, objects, place and way of filming, ignoring crops, "
        "captions, watermarks and compression. Answer same_image (a frame and a still are the same picture), "
        "same_scene_or_event (clearly the same people and place, or the same recording at another moment), different, "
        "or cannot_tell (too little to go on). Reason in one sentence."
    )
    out = get_grok_search_json_response(prompt, SCHEMA, image_urls=[*post_frames, *stills], search=False)
    return out["relation"], out["reason"]


def check(source_url: str, note_urls: List[str], verified_pages: List[str], post_image_url: Optional[str],
          post_frames: Optional[List[str]] = None) -> Tuple[List[str], List[str]]:
    """(problems, notes for the log). Problems send the note back for repair."""
    if not needs_check(source_url, note_urls, verified_pages, bool(post_image_url)):
        return [], []
    img = lead_image(source_url)
    if not img:
        return [], [f"image not checked (no readable lead image): {source_url}"]
    try:
        stills = youtube_stills(source_url) if post_frames else []
        relation, reason = compare_videos(post_frames[:4], stills) if stills else compare(post_image_url, img)
    except Exception as e:
        return [], [f"image not checked ({type(e).__name__}): {source_url}"]
    if stills and relation == "cannot_tell":
        return [
            f"the frames do not show whether the post's video comes from the video named as its source ({reason}): {source_url}. "
            "Do not say it is this video; say only what the pages you cite establish"
        ], [f"image check cannot_tell: {source_url}"]
    if relation != "different":
        return [], [f"image check {relation}: {source_url}"]
    return [
        f"the page named as the image's source shows a different picture ({reason}): {source_url}. "
        "Cite a page that carries the same image, or do not say where the image is from"
    ], [f"image check different: {source_url}"]
