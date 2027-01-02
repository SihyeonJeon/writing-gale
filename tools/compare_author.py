"""Does showing who posted it (name, handle, profile text) keep the writer from noting jokes? No submissions.

Two groups from the public notes: posts that two or more people called clear satire, with no Helpful note saying they
mislead, where no note should be written; and posts with a Helpful note, where one should. Each is written once without the
author line, once with it, and once with it and a reworded question. Replies and image search are left out of both ways. Prints counts; the texts go to a file.

    uv run tools/compare_author.py <shard> <shards> <joke posts> <other posts> <out.json>
"""
import csv, json, os, random, subprocess, sys, tempfile, threading, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "src")]
from public_data import COL, load
from cnapi.get_api_eligible_posts import _parse_posts_eligible_response
from note_writer import llm_util, reverse_image, write_note

shard, shards, jokes_n, others_n, out = *map(int, sys.argv[1:5]), sys.argv[5]
T0, H, MIS = time.time(), "CURRENTLY_RATED_HELPFUL", "MISINFORMED_OR_POTENTIALLY_MISLEADING"
SINCE = 1796083200000  # 2026-12-01 UTC
with ThreadPoolExecutor(2) as ex:
    N = ex.submit(load, "notes", COL.format('$c["createdAtMillis"]>=%d' % SINCE)); S = ex.submit(load, "noteStatusHistory", COL.format('$c["createdAtMillis"]>=%d' % SINCE))
    notes, st = N.result()[0], {r["noteId"]: r["currentStatus"] for r in S.result()[0]}
satire, ref, bad = defaultdict(set), {}, Counter()
for r in notes:
    if r.get("notMisleadingClearlySatire") == "1": satire[r["tweetId"]].add(r["noteAuthorParticipantId"])
    if r["classification"] == MIS:
        if st.get(r["noteId"]) == H: ref[r["tweetId"]] = r["summary"]
        bad[r["tweetId"], st.get(r["noteId"])] += 1
jokes = sorted(p for p, w in satire.items() if len(w) >= 2 and p not in ref); others = sorted(p for p in ref if p not in satire)
print(f"posts called satire by 2+: {sum(len(w) >= 2 for w in satire.values())}, with a Helpful note against them: {sum(len(w) >= 2 and p in ref for p, w in satire.items())}; "
      f"notes against the {len(jokes)} others: Not Helpful {sum(bad[p, 'CURRENTLY_RATED_NOT_HELPFUL'] for p in jokes)} of {sum(bad[p, s] for p in jokes for s in set(st.values()) | {None})}", flush=True)
random.Random(5).shuffle(jokes); random.Random(5).shuffle(others)
kind = {**{p: "joke" for p in jokes[:jokes_n]}, **{p: "helpful" for p in others[:others_n]}}; mine = list(kind)[shard::shards]
raw = subprocess.run(["xurl", "/2/tweets?ids=" + ",".join(mine) + "&tweet.fields=author_id,created_at,referenced_tweets,note_tweet,public_metrics,lang"
      "&user.fields=id,name,username,description,verified,public_metrics&expansions=author_id,referenced_tweets.id.author_id,attachments.media_keys,referenced_tweets.id,referenced_tweets.id.attachments.media_keys"
      "&media.fields=alt_text,duration_ms,height,media_key,preview_image_url,type,url,width,variants"], capture_output=True, text=True).stdout
posts = {p.post.post_id: p for p in _parse_posts_eligible_response(json.loads(raw[: raw.rfind("}") + 1]))}

here, videos, lock = threading.local(), {}, threading.Lock()
inspect = write_note.inspect_video
def video_once(pwc):
    with lock:  # one transcription at a time; both ways see the same frames and transcript
        if pwc.post.post_id not in videos: videos[pwc.post.post_id] = inspect(pwc)
    return videos[pwc.post.post_id]
def saved(pwc, frames=None):
    return None
write_note.inspect_video, reverse_image.search, write_note.claim_opinion_score = video_once, saved, lambda *a, **k: None
line = write_note._author_line; os.environ["SHOW_AUTHOR"] = "1"
write_note._author_line = lambda post: line(post) if here.arm != "without" else ""
# "believe": with the author line, and the writer is asked whether readers come to believe something false, not whether the post is false.
WORDS = (("determine if what a reader takes away from the post is false.", "determine if readers of the post come to believe something false."),
         ("If it is false, then your decision", "If they do, then your decision"),
         ("what a reader takes away from the post, which the note shows to be false.", "what readers of the post come to believe, which the note shows to be false."))
ask = write_note._get_prompt_for_note_writing
def worded(*a, **k):
    text = ask(*a, **k)
    for old, new in WORDS if here.arm == "believe" else ():
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text
write_note._get_prompt_for_note_writing = worded

ARMS = ("with", "without", "believe")
RELATION = {"type": "object", "properties": {"reason": {"type": "string"}, "relation": {"type": "string", "enum": ["same_correction", "compatible_but_other_point", "contradicts"]}}, "required": ["reason", "relation"], "additionalProperties": False}
def run(job):
    p, arm = job; here.arm = arm; r = {"post": p, "arm": arm, "kind": kind[p]}
    if llm_util.USAGE["usd"] > 0.25: return {**r, "end": "budget"}
    try: res = write_note.research_post_and_write_note(posts[p])
    except Exception as e: return {**r, "end": "crash", "why": str(e)[:200]}
    r["end"] = "note" if res.note else res.refusal or ("gate_failed" if "GATE_FAILED" in str(res.error) else "error"); r["why"] = str(res.error or "")[:300]
    if res.note:
        r["note"], r["tags"] = res.note.note_text, [t.value for t in res.note.misleading_tags]
        if p in ref:
            try: r["relation"] = llm_util.get_grok_search_json_response(f"Two notes on the same post on X.\n\nPost:\n{posts[p].post.text}\n\nNote A (rated helpful by readers):\n{ref[p]}\n\nNote B:\n{r['note']}\n\nHow does note B relate to note A? same_correction: B tells the reader the same main thing is false for the same reason. contradicts: both cannot be true, for example they name different origins for the same picture. Otherwise compatible_but_other_point.", RELATION, search=False)["relation"]
            except Exception: r["relation"] = "unjudged"
    return r


jobs = [(p, a) for p in mine if p in posts for a in ARMS]
with ThreadPoolExecutor(6) as ex: done = list(ex.map(run, jobs))
json.dump({"done": done, "ref": {p: ref.get(p) for p in mine}, "author": {p: line(posts[p].post) for p in posts}, "text": {p: posts[p].post.text for p in posts}}, open(out, "w"), ensure_ascii=False)
for k in ("joke", "helpful"):
    for a in ARMS:
        d = [r for r in done if r["arm"] == a and r["kind"] == k]
        print(a, k, len(d), dict(Counter(r["end"] for r in d)), dict(Counter(r["relation"] for r in d if "relation" in r)))
print(f"${llm_util.USAGE['usd']:.3f}, {time.time() - T0:.0f} s")
