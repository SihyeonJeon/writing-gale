"""Write notes with and without the replies under the post, and compare them. No submissions.

"with" shows the replies the post had when we researched it (posts of the last week only: the search reaches back no further).
With "pages" as the last argument no replies are read, and "with" opens the cited pages that research did not.

Posts we researched live, with the image search results saved then (no new image searches), on which another writer's note
is rated Helpful. Each post is written REPEATS times each way; the model then says how each note relates to the Helpful
one without being told which way it was written. Prints counts; the texts go to a file for reading locally.

    uv run tools/compare_plan.py data/ledger.jsonl <shard> <shards> <posts> <out.json> [pages]
"""
import csv, io, json, os, random, subprocess, sys, tempfile, threading, time, urllib.request, zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from cnapi import replies
from cnapi.get_api_eligible_posts import _parse_posts_eligible_response
from agent import backend
from note_writer import llm_util, reverse_image, write_note
from note_writer.gates import extract_urls
from note_writer.support import page_text

shard, shards, want, out = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
PAGES = sys.argv[6:] == ["pages"]
REPEATS, T0 = 2, time.time(); csv.field_size_limit(10**9)
BASE = "https://ton.twimg.com/birdwatch-public-data/{d:%Y/%m/%d}/{kind}/{kind}-{i:05d}.zip"

hits, own, asked = {}, set(), {}
for line in open(sys.argv[1]):
    if '"feed_observed"' in line or '"seen"' in line: continue
    try: r = json.loads(line)
    except json.JSONDecodeError: continue
    if r.get("decision") == "submitted": own.add(str(r.get("note_id")))
    if r.get("decision") == "research_completed" and r.get("test_mode") is not True:
        ts = datetime.fromisoformat(r["ts"])
        if PAGES or ts > datetime.now(timezone.utc) - timedelta(days=6.5): hits.setdefault(str(r["post_id"]), None); asked[str(r["post_id"])] = ts
    for t in r.get("validation_trace") or []:
        if t["stage"] == "media_search_inputs" and r["post_id"] in asked: hits[str(r["post_id"])] = t.get("reverse_image_results") or None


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
print(f"posts with research saved: {len(hits)}; with a Helpful note by someone else: {total}; this shard: {len(mine)}", flush=True)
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
    return hits[pwc.post.post_id]
check = write_note.image_check.check
def logged(*args):
    problems, log = check(*args); here.log = here.log + [x.split(": http")[0] for x in log]
    return problems, log
write_note.image_check.check = logged
write_note.inspect_video, reverse_image.search, write_note.claim_opinion_score = video_once, saved, lambda *a, **k: None

RELATION = {"type": "object", "properties": {"reason": {"type": "string"}, "relation": {"type": "string", "enum": ["same_correction", "compatible_but_other_point", "contradicts"]}}, "required": ["reason", "relation"], "additionalProperties": False}
answers = {}
os.environ["READ_REPLIES"] = "0" if PAGES else "1"
for p in () if PAGES else posts:
    try: answers[p] = replies.replies(p, asked[p])
    except Exception as e: print("posts with replies unread:", type(e).__name__)
print("posts with replies shown:", sum(bool(v) for v in answers.values()), "of", len(posts), "; replies shown", sum(map(len, answers.values())), flush=True)
replies.replies = lambda p, before=None: answers.get(p, []) if here.arm == "with" else []
if PAGES: backend.open_cited = lambda: here.arm == "with"
BACKED = {"type": "object", "properties": {"reason": {"type": "string"}, "backing": {"type": "string", "enum": ["pages_state_it", "pages_state_part", "pages_do_not_state_it"]}}, "required": ["reason", "backing"], "additionalProperties": False}
def backed(p, note):
    shown = "\n\n".join(f"{u}:\n{(page_text(u) or 'could not be read')[:7000]}" for u in extract_urls(note)[:3])
    return llm_util.get_grok_search_json_response(f"A post on X, a note correcting it, and the pages the note links.\n\nPost:\n{posts[p].post.text}\n\nNote:\n{note}\n\nPages:\n{shown}\n\nDo the pages themselves state what the note tells readers about this post, or does the note join things no page joins, such as a shared name or a look?", BACKED, search=False)
def run(job):
    p, arm, k = job; here.arm = arm; here.log = []; r = {"post": p, "arm": arm, "k": k}
    if llm_util.USAGE["usd"] > 0.35: return {**r, "end": "budget"}
    try: res = write_note.research_post_and_write_note(posts[p])
    except Exception as e: return {**r, "end": "crash", "why": str(e)[:200]}
    r["queries"] = [t["args"] for d in res.validation_trace if d["stage"] == "draft" for t in d["response"].get("_tool_trace", [])]; r["video"] = bool(videos.get(p))
    r["image_log"] = here.log
    r["other_picture"] = any("different picture" in x for g in res.validation_trace if g["stage"] == "gates" for x in g["problems"])
    r["end"] = "note" if res.note else res.refusal or ("gate_failed" if "GATE_FAILED" in str(res.error) else "error"); r["why"] = str(res.error or "")[:300]
    if res.note:
        r["note"] = res.note.note_text
        try: v = llm_util.get_grok_search_json_response(f"Two notes on the same post on X.\n\nPost:\n{posts[p].post.text}\n\nNote A (rated helpful by readers):\n{ref[p]}\n\nNote B:\n{r['note']}\n\nHow does note B relate to note A? same_correction: B tells the reader the same main thing is false for the same reason. contradicts: both cannot be true, for example they name different origins for the same picture. Otherwise compatible_but_other_point.", RELATION, search=False); r["relation"], r["reason"] = v["relation"], v["reason"]
        except Exception as e: r["relation"] = "unjudged"
        try: v = backed(p, r["note"]); r["backing"], r["why_backed"] = v["backing"], v["reason"]
        except Exception as e: r["backing"] = "unjudged"
    return r


jobs = [(p, a, k) for p in mine if p in posts for k in range(REPEATS) for a in ("with", "without")]
with ThreadPoolExecutor(5) as ex: done = list(ex.map(run, jobs))
json.dump({"replies": answers, "done": done, "ref": {p: ref[p] for p in mine}, "text": {p: posts[p].post.text for p in mine if p in posts}}, open(out, "w"), ensure_ascii=False)
for a in ("with", "without"):
    for kind in (True, False):
        d = [r for r in done if r["arm"] == a and r.get("video", False) == kind]
        print(a, "video" if kind else "photo", len(d), dict(Counter(r["end"] for r in d)), dict(Counter(r["relation"] for r in d if "relation" in r)), "named another picture as the source:", sum(r.get("other_picture", False) for r in d))
n = [r for r in done if r["end"] == "note"]
for k in ("not checked", "same", "none named"):
    d = [r for r in n if (k in " ".join(r["image_log"]) if k != "none named" else not r["image_log"])]
    print("with or without, source comparison", k, len(d), dict(Counter(r["relation"] for r in d)))
print(f"${llm_util.USAGE['usd']:.3f}, {time.time() - T0:.0f} s")
