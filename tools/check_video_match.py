"""Does comparing several moments tell a video's YouTube original better than its thumbnail? Pairs come from other
writers' Helpful notes that link YouTube on a post with a video; wrong pairs take another post's link. Counts only.

    uv run tools/check_video_match.py <our writer id> [posts]
"""
import json, os, re, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "src")]
from public_data import COL, load
from cnapi.get_api_eligible_posts import _parse_posts_eligible_response
from cnapi.xurl_util import run_xurl
from note_writer import image_check as ic, llm_util, reverse_image, video

own, want, T0 = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40, time.time()
video._transcribe = lambda *a: ("", "")  # frames are enough here
with ThreadPoolExecutor(2) as ex:
    B = ex.submit(load, "notes", COL.format('$c["createdAtMillis"]>=1796083200000 && $c["summary"] ~ /youtu/'))
    C = ex.submit(load, "noteStatusHistory", COL.format('$c["createdAtMillis"]>=1796083200000 && $c["currentStatus"]=="CURRENTLY_RATED_HELPFUL"'))
    good = {r["noteId"] for r in C.result()[0]}; notes = [r for r in B.result()[0] if r["noteId"] in good and r["noteAuthorParticipantId"] != own]
SAYS = re.compile(r"\b(original|footage|clip|video|film(ed)?|taken|from)\b", re.I)
link = {}
for r in sorted(notes, key=lambda r: r["createdAtMillis"], reverse=True):
    u = re.findall(r"https?://\S+", r["summary"]); y = [x for x in u if ic.youtube_stills(x)]
    if len(y) == 1 and SAYS.search(r["summary"]): link.setdefault(r["tweetId"], y[0])
ids = list(link)[: want * 4]
posts = []
for i in range(0, len(ids), 100):
    q = f"/2/tweets?ids={','.join(ids[i:i + 100])}&tweet.fields=author_id,created_at,referenced_tweets,note_tweet,public_metrics,lang&expansions=attachments.media_keys&media.fields=alt_text,duration_ms,height,media_key,preview_image_url,type,url,width,variants"
    posts += _parse_posts_eligible_response(run_xurl(["xurl", q]))
posts = [p for p in posts if video.first_video(p)][:want]
print(f"{len(good)} Helpful notes, {len(link)} with one YouTube link, {len(ids)} posts read, {len(posts)} with a video, {time.time() - T0:.0f} s", flush=True)


def look(p):
    try: v = video.inspect_video(p); return p, v.frames if v else []
    except Exception: return p, []


with ThreadPoolExecutor(6) as ex: seen = [(p, f) for p, f in ex.map(look, posts) if f]
print(f"{len(seen)} videos opened, {time.time() - T0:.0f} s", flush=True)


def judge(job):
    k, right, way = job; p, frames = seen[k]
    url = link[seen[k if right else (k + 7) % len(seen)][0].post.post_id]
    try: return right, way, k, (ic.compare(reverse_image.first_image_url(p), ic.lead_image(url)) if way == "thumbnail" else ic.compare_videos(frames, ic.youtube_stills(url)))[0]
    except Exception as e: return right, way, k, type(e).__name__


with ThreadPoolExecutor(12) as ex: got = list(ex.map(judge, [(k, r, w) for k in range(len(seen)) for r in (True, False) for w in ("thumbnail", "moments")]))
for right in (True, False):
    for way in ("thumbnail", "moments"): print("the note's link" if right else "another post's link", way, dict(Counter(x[3] for x in got if x[0] == right and x[1] == way)))
rel = {(x[0], x[1], x[2]): x[3] for x in got}
print("the note's link, thumbnail -> moments", dict(Counter((rel[True, "thumbnail", k], rel[True, "moments", k]) for k in range(len(seen)))))
print(f"${llm_util.USAGE['usd']:.3f}, {time.time() - T0:.0f} s")
