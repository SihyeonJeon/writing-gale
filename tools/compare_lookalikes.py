"""Write notes with and without the partly similar pages of the reverse image search, and compare them. No submissions.

Posts we researched live, with the image search results saved then (no new image searches), on which another writer's note
is rated Helpful. Each post is written REPEATS times each way; the model then says how each note relates to the Helpful
one without being told which way it was written. Prints counts; the texts go to a file for reading locally.

    uv run tools/compare_lookalikes.py data/ledger.jsonl <shard> <shards> <posts> <out.json>
"""
import csv, io, json, os, random, subprocess, sys, tempfile, threading, time, urllib.request, zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from agent.tools import FACT_CHECK_SITES
from cnapi.get_api_eligible_posts import _parse_posts_eligible_response
from note_writer import llm_util, reverse_image, write_note
from note_writer.gates import extract_urls

shard, shards, want, out = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
REPEATS, T0 = 2, time.time(); csv.field_size_limit(10**9)
BASE = "https://ton.twimg.com/birdwatch-public-data/{d:%Y/%m/%d}/{kind}/{kind}-{i:05d}.zip"
keep = lambda g: g["full"] or any(s in g["url"] for s in FACT_CHECK_SITES)

hits, own = {}, set()
for line in open(sys.argv[1]):
    if '"feed_observed"' in line or '"seen"' in line: continue
    try: r = json.loads(line)
    except json.JSONDecodeError: continue
    if r.get("decision") == "submitted": own.add(str(r.get("note_id")))
    for t in r.get("validation_trace") or []:
        f = t.get("reverse_image_results") if t["stage"] == "media_search_inputs" else None
        if f and any(not keep(g) for g in f["pages"]): hits[str(r["post_id"])] = f


def files(kind):
    for back in range(6):
        d, got = datetime.now(timezone.utc) - timedelta(days=back), []
        while True:
            path = tempfile.mktemp(suffix=".zip")
            try: urllib.request.urlretrieve(BASE.format(d=d, kind=kind, i=len(got)), path)
            except Exception: break
            got.append(path)
        if got: return got
    raise SystemExit("no " + kind)


def rows(paths):
    for p in paths:
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                with z.open(n) as f: yield from csv.DictReader(io.TextIOWrapper(f, "utf-8", newline=""), delimiter="\t")


with ThreadPoolExecutor(2) as ex: N, H = ex.map(files, ("notes", "noteStatusHistory"))
notes = {r["noteId"]: r for r in rows(N) if r["tweetId"] in hits and r["noteId"] not in own}
ref = {notes[r["noteId"]]["tweetId"]: notes[r["noteId"]]["summary"] for r in rows(H) if r["noteId"] in notes and r["currentStatus"] == "CURRENTLY_RATED_HELPFUL"}
chosen = sorted(ref); random.Random(5).shuffle(chosen); total = len(chosen); mine = chosen[:want][shard::shards]
print(f"posts with partly similar pages saved: {len(hits)}; with a Helpful note by someone else: {total}; this shard: {len(mine)}", flush=True)
raw = subprocess.run(["xurl", "/2/tweets?ids=" + ",".join(mine) + "&tweet.fields=author_id,created_at,referenced_tweets,note_tweet,public_metrics,lang"
      "&expansions=attachments.media_keys,referenced_tweets.id,referenced_tweets.id.attachments.media_keys"
      "&media.fields=alt_text,duration_ms,height,media_key,preview_image_url,type,url,width,variants"], capture_output=True, text=True).stdout
posts = {p.post.post_id: p for p in _parse_posts_eligible_response(json.loads(raw[: raw.rfind("}") + 1]))}

here, videos, lock = threading.local(), {}, threading.Lock()
inspect = write_note.inspect_video
def video_once(pwc):
    with lock:  # one transcription at a time; both ways see the same frames and transcript
        if pwc.post.post_id not in videos: videos[pwc.post.post_id] = inspect(pwc)
    return videos[pwc.post.post_id]
def saved(pwc, frames=None):
    f = hits[pwc.post.post_id]
    return {**f, "pages": [g for g in f["pages"] if keep(g)]} if here.arm == "without" else f
write_note.inspect_video, reverse_image.search, write_note.claim_opinion_score = video_once, saved, lambda *a, **k: None

RELATION = {"type": "object", "properties": {"reason": {"type": "string"}, "relation": {"type": "string", "enum": ["same_correction", "compatible_but_other_point", "contradicts"]}}, "required": ["reason", "relation"], "additionalProperties": False}
def run(job):
    p, arm, k = job; here.arm = arm; r = {"post": p, "arm": arm, "k": k}
    if llm_util.USAGE["usd"] > 0.6: return {**r, "end": "budget"}
    try: res = write_note.research_post_and_write_note(posts[p])
    except Exception as e: return {**r, "end": "crash", "why": str(e)[:200]}
    r["end"] = "note" if res.note else res.refusal or ("gate_failed" if "GATE_FAILED" in str(res.error) else "error"); r["why"] = str(res.error or "")[:300]
    if res.note:
        r["note"] = res.note.note_text; dropped = {g["url"].rstrip("/") for g in hits[p]["pages"] if not keep(g)}
        r["cites_lookalike"] = any(u.rstrip("/") in dropped for u in extract_urls(r["note"]))
        try: v = llm_util.get_grok_search_json_response(f"Two notes on the same post on X.\n\nPost:\n{posts[p].post.text}\n\nNote A (rated helpful by readers):\n{ref[p]}\n\nNote B:\n{r['note']}\n\nHow does note B relate to note A? same_correction: B tells the reader the same main thing is false for the same reason. contradicts: both cannot be true, for example they name different origins for the same picture. Otherwise compatible_but_other_point.", RELATION, search=False); r["relation"], r["reason"] = v["relation"], v["reason"]
        except Exception as e: r["relation"] = "unjudged"
    return r


jobs = [(p, a, k) for p in mine if p in posts for k in range(REPEATS) for a in ("with", "without")]
with ThreadPoolExecutor(8) as ex: done = list(ex.map(run, jobs))
json.dump({"done": done, "ref": {p: ref[p] for p in mine}, "text": {p: posts[p].post.text for p in mine if p in posts}}, open(out, "w"), ensure_ascii=False)
for a in ("with", "without"):
    d = [r for r in done if r["arm"] == a]
    print(a, len(d), dict(Counter(r["end"] for r in d)), dict(Counter(r["relation"] for r in d if "relation" in r)), "cites a lookalike:", sum(r.get("cites_lookalike", False) for r in d))
print(f"${llm_util.USAGE['usd']:.3f}, {time.time() - T0:.0f} s")
