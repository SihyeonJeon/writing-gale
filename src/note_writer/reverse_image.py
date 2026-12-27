"""
Reverse image search for a post's picture: where else on the web does this image appear?

Most helpful media notes say what the image really is and link the original ("the photo is from a 2019
flood in Venice"). A text search rarely finds that; a search by the image itself does. This calls Google
Cloud Vision's web detection once per post and hands the model the pages carrying the same image, as
leads to open and verify.

Needs GOOGLE_VISION_API_KEY; without it nothing happens. Calls are counted in the ledger and capped
(MONTHLY_CAP per 30 days, DAILY_CAP per 24 hours) to stay inside the API's free monthly allowance.
"""

import base64
import os
import threading
from typing import Dict, List, Optional

import requests

import ledger
from data_models import PostWithContext

ENDPOINT = "https://vision.googleapis.com/v1/images:annotate"
MONTHLY_CAP = int(os.getenv("VISION_MONTHLY_CAP", "900"))
DAILY_CAP = int(os.getenv("VISION_DAILY_CAP", "30"))
# Fact-check pages are usually partial matches and fell after the full-match reposts when 8 were kept; with 15,
# contradicting notes on 120 media posts went from 8 to 6.
MAX_PAGES = 15
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"
_budget_lock = threading.Lock()


def first_image_url(pwc: PostWithContext) -> Optional[str]:
    """The post's own first photo, else its video thumbnail, else the quoted post's."""
    for post in [pwc.post, pwc.quoted_post]:
        for m in post.media if post else []:
            u = m.url if m.media_type == "photo" else m.preview_image_url
            if u:
                return u
    return None


def within_budget() -> bool:
    month = [r for r in ledger.records_since(24 * 30) if r.get("decision") == "vision"]
    day = [r for r in ledger.records_since(24) if r.get("decision") == "vision"]
    return len(month) < MONTHLY_CAP and len(day) < DAILY_CAP


def web_detect(image_bytes: bytes, key: str) -> Optional[Dict]:
    body = {
        "requests": [{
            "image": {"content": base64.b64encode(image_bytes).decode()},
            "features": [{"type": "WEB_DETECTION", "maxResults": 20}],
        }]
    }
    try:
        r = requests.post(ENDPOINT, headers={"x-goog-api-key": key}, json=body, timeout=30)
        if r.status_code != 200:
            return None
        return ((r.json().get("responses") or [{}])[0]).get("webDetection") or {}
    except (requests.RequestException, ValueError):
        return None


def summarise(web: Dict) -> Dict:
    pages = []
    for p in web.get("pagesWithMatchingImages") or []:
        # Pages carrying the whole image say more about its origin than pages with a crop of it.
        full = bool(p.get("fullMatchingImages"))
        if p.get("url"):
            pages.append({"url": p["url"], "title": (p.get("pageTitle") or "").strip()[:120], "full": full})
    pages.sort(key=lambda p: not p["full"])
    return {
        "best_guess": [g.get("label") for g in web.get("bestGuessLabels") or [] if g.get("label")],
        "entities": [e["description"] for e in (web.get("webEntities") or [])[:6] if e.get("description")],
        "pages": pages[:MAX_PAGES],
    }


def search(pwc: PostWithContext, frames: Optional[List[str]] = None) -> Optional[Dict]:
    """Summary of where the post's image appears, or None (no image, no key, over budget, or failure)."""
    key = os.getenv("GOOGLE_VISION_API_KEY")
    if not key:
        return None
    # Different moments locate matching recordings that use a different thumbnail or opening shot.
    inputs = list(dict.fromkeys([frames[0], frames[len(frames) // 2]])) if frames else []
    if not inputs:
        url = first_image_url(pwc)
        inputs = [url] if url else []
    if not inputs:
        return None
    found = []
    for index, url in enumerate(inputs[:2]):
        if not within_budget():
            break
        try:
            if url.startswith('data:image/'):
                content = base64.b64decode(url.split(',', 1)[1], validate=True)
            else:
                with requests.get(url, timeout=20, headers={"User-Agent": UA}, stream=True) as img:
                    if img.status_code != 200 or not img.headers.get("Content-Type", "").startswith("image/"):
                        continue
                    content = img.raw.read(10_000_001, decode_content=True)
            if not content or len(content) > 10_000_000:
                continue
        except (requests.RequestException, ValueError, IndexError):
            continue
        with _budget_lock:
            if not within_budget():
                break
            frame_index = (0 if index == 0 else len(frames) // 2) if frames else None
            ledger.record(pwc.post.post_id, "vision", input_kind="video_frame" if frames else "image", frame_index=frame_index)
        web = web_detect(content, key)
        if web is not None:
            hit = summarise(web)
            hit["frame_index"] = frame_index
            found.append(hit)
    if not found:
        return None
    pages = {}
    for hit in found:
        for page in hit["pages"]:
            previous = pages.get(page["url"])
            indices = set((previous or {}).get("matched_frame_indices", []))
            if hit["frame_index"] is not None:
                indices.add(hit["frame_index"])
            if previous is None or (page["full"] and not previous["full"]):
                pages[page["url"]] = dict(page)
            pages[page["url"]]["matched_frame_indices"] = sorted(indices)
    return {
        "best_guess": list(dict.fromkeys(g for h in found for g in h["best_guess"])),
        "entities": list(dict.fromkeys(e for h in found for e in h["entities"])),
        "pages": sorted(pages.values(), key=lambda p: (-len(p["matched_frame_indices"]), not p["full"]))[:MAX_PAGES],
        "searched_images": len(found),
    }


def describe_for_prompt(found: Optional[Dict]) -> str:
    # Without a page that carries the image, the labels are guesses ("Opossum" for a blurred helmet camera).
    if not found or not found["pages"]:
        return ""
    out = "\nReverse image search of the post's image or sampled video frames (leads only; open a page and check its date before relying on it):\n"
    if found["best_guess"]:
        out += f"- Search engine's best guess: {', '.join(found['best_guess'])}\n"
    if found["entities"]:
        out += f"- Related entities: {', '.join(found['entities'])}\n"
    for p in found["pages"]:
        frames = f" [matching sampled frames: {p['matched_frame_indices']}]" if p.get("matched_frame_indices") else ""
        out += f"- {'Same image' if p['full'] else 'Partly similar image, often a different picture,'} on: {p['url']}" + (f" ({p['title']})" if p["title"] else "") + frames + "\n"
    return out


def page_urls(found: Optional[Dict]) -> List[str]:
    return [p["url"] for p in (found or {}).get("pages", [])]


def same_image_urls(found: Optional[Dict]) -> List[str]:
    """Pages the search says carry the whole image. A partial match does not vouch for a source: of four submitted
    notes that named one as the picture's origin, three were wrong or rated Not Helpful."""
    return [p["url"] for p in (found or {}).get("pages", []) if p["full"]]
