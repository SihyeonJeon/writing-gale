"""Can the post alone tell whether a note on it will be rated well? The model sees the post, never the note or its rating.
With "claim" as the third argument it sees the note too, and tells whether the note shows a claim of the post to be false.

    uv run tools/check_need.py <our writer id> <notes per group> [claim]
"""
import html, json, os, random, subprocess, sys, tempfile, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "src")]
from public_data import COL, load
from agent import backend
from data_models import Media, Post, PostWithContext
from note_writer import write_note

own, size, rnd, T0 = sys.argv[1], int(sys.argv[2]), random.Random(1), time.time()
START = int(datetime(2026, 12, 11, tzinfo=timezone.utc).timestamp() * 1000)
MIS = "MISINFORMED_OR_POTENTIALLY_MISLEADING"
with ThreadPoolExecutor(2) as ex:
    A = ex.submit(load, "userEnrollment", COL.format('$c["enrollmentState"] ~ /^api/')); B = ex.submit(load, "notes", COL.format(f'$c["createdAtMillis"]>={START}'))
    api = {r["participantId"] for r in A.result()[0]}; notes = {r["noteId"]: r for r in B.result()[0]}
unneeded = {r["tweetId"] for r in notes.values() if r["classification"] != MIS}
pool = [i for i, r in notes.items() if r["noteAuthorParticipantId"] in api and r["classification"] == MIS]
want = tempfile.mktemp(); open(want, "w").write("\n".join(pool))
R, _ = load("noteRatings", "NR==FNR{w[$1]=1;next} FNR==1||($1 in w)", want, 8)
VAL = {"HELPFUL": 1, "SOMEWHAT_HELPFUL": .5, "NOT_HELPFUL": 0}; by = defaultdict(list)
for r in R:
    if r["helpfulnessLevel"] in VAL: by[r["noteId"]].append(VAL[r["helpfulnessLevel"]])
rate = {i: sum(v) / len(v) for i, v in by.items() if len(v) >= 5}
who = lambda i: notes[i]["noteAuthorParticipantId"]
print(f"{len(pool)} API notes since Dec 11, {len(rate)} with 5+ ratings, {time.time() - T0:.0f} s", flush=True)
seen, groups = set(), {"ours": [i for i in rate if who(i) == own]}
seen |= {notes[i]["tweetId"] for i in groups["ours"]}
for name, f in (("low", lambda x: x < .5), ("high", lambda x: x >= .8)):
    ids = [i for i in rate if who(i) != own and f(rate[i])]; rnd.shuffle(ids); out = []
    print(f"{name}: {len(ids)} notes by {len({who(i) for i in ids})} writers")
    for i in ids:
        if notes[i]["tweetId"] not in seen and len(out) < size: seen.add(notes[i]["tweetId"]); out.append(i)
    groups[name] = out
posts, ids = {}, sorted(seen)


def lookup(part):
    q = "/2/tweets?ids=" + ",".join(part) + "&tweet.fields=created_at,author_id,note_tweet,referenced_tweets&expansions=attachments.media_keys,referenced_tweets.id&media.fields=url,preview_image_url,type"
    d = json.loads(subprocess.run(["xurl", q], capture_output=True, text=True).stdout); inc = d.get("includes", {}); media = {m["media_key"]: m for m in inc.get("media", [])}; refs = {t["id"]: t for t in inc.get("tweets", [])}
    def post(t):
        return Post(post_id=t["id"], author_id=t.get("author_id") or "", created_at=t["created_at"], text=(t.get("note_tweet") or {}).get("text") or t["text"],
                    media=[Media(media_key=m, media_type=media[m]["type"], url=media[m].get("url"), preview_image_url=media[m].get("preview_image_url")) for m in (t.get("attachments") or {}).get("media_keys", []) if m in media])
    for t in d.get("data", []):
        rel = {r["type"]: refs.get(r["id"]) for r in t.get("referenced_tweets") or []}
        posts[t["id"]] = PostWithContext(post=post(t), quoted_post=post(rel["quoted"]) if rel.get("quoted") else None, in_reply_to_post=post(rel["replied_to"]) if rel.get("replied_to") else None)


with ThreadPoolExecutor(4) as ex: list(ex.map(lookup, [ids[k:k + 100] for k in range(0, len(ids), 100)]))
print(f"posts still public: {len(posts)} of {len(ids)}, {time.time() - T0:.0f} s", flush=True)
NEED = {"type": "object", "additionalProperties": False, "properties": {
    "takeaway": {"type": "string"}, "claim": {"type": "string"},
    "claim_type": {"type": "string", "enum": ["event_or_fact", "media_shows", "prediction_or_opinion", "joke_or_banter", "no_claim"]},
    "readers_take_it": {"type": "string", "enum": ["as_fact", "as_opinion", "as_joke"]},
    "checkable": {"type": "boolean"}, "need": {"type": "integer"}}}
NEED["required"] = list(NEED["properties"])
PROMPT = """Read this post with its images and any quoted post.
- takeaway: what a reader comes away believing, in one sentence.
- claim: the specific claim that takeaway rests on (empty if none).
- claim_type: what that claim is.
- readers_take_it: how most readers of the post take it.
- checkable: could published sources settle the claim?
- need: from 0 to 100, how likely people who usually disagree with each other would all say this post needs a correcting note.

Post:
{post}"""


CLAIM_MODE = len(sys.argv) > 3 and sys.argv[3] == "claim"
CLAIM = {"type": "object", "additionalProperties": False, "properties": {
    "note_facts": {"type": "string"}, "post_words": {"type": "string"},
    "source": {"type": "string", "enum": ["post_text", "image_or_video", "quoted_post", "none"]},
    "kind": {"type": "string", "enum": ["fact", "opinion_or_prediction", "joke_or_fiction", "none"]},
    "result": {"type": "string", "enum": ["false", "misleading_without_it", "still_true", "no_such_claim"]},
    "central": {"type": "boolean"}}}
CLAIM["required"] = list(CLAIM["properties"])
CLAIM_PROMPT = """Read the post with its images and any quoted post, and the note written about it. Take the note's facts as true.
- note_facts: what the note reports, in one sentence.
- post_words: the exact words of the post, or what its image or video presents, that those facts bear on (empty if none).
- source: where those words are.
- kind: what those words are.
- result: given the note's facts, are those words false, do they lead readers to a false belief, are they still true, or does the post make no such claim?
- central: are those words the main thing the post tells its readers?

Post:
{post}

Note:
{note}"""


def ask(i):
    p = posts.get(notes[i]["tweetId"])
    if not p: return None
    shown = write_note._get_post_with_context_description_for_prompt(p)
    prompt, schema = (CLAIM_PROMPT.format(post=shown, note=html.unescape(notes[i]["summary"])), CLAIM) if CLAIM_MODE else (PROMPT.format(post=shown), NEED)
    try: v = backend.search_json_response(prompt, schema, image_urls=write_note._image_urls(p), search=False)
    except Exception as e: return {"error": type(e).__name__}
    return {**v, "i": i, "w": who(i), "s": rate[i], "nn": notes[i]["tweetId"] in unneeded}


todo = [(g, i) for g, v in groups.items() for i in v]
with ThreadPoolExecutor(40) as ex: got = list(ex.map(lambda t: ask(t[1]), todo))
print(f"errors {dict(Counter(r['error'] for r in got if r and 'error' in r))}, ${backend.usd():.2f}, {time.time() - T0:.0f} s")
G = {g: [r for (h, _), r in zip(todo, got) if h == g and r and "error" not in r] for g in groups}
auc = lambda a, b: sum((x > y) + (x == y) / 2 for x in a for y in b) / (len(a) * len(b)) if a and b else float("nan")
def ci(hi, lo):
    b = sorted(auc(rnd.choices(hi, k=len(hi)), rnd.choices(lo, k=len(lo))) for _ in range(200)); return f"{auc(hi, lo):.3f} (95% {b[5]:.3f}-{b[194]:.3f}), {len(hi)} against {len(lo)}"
if CLAIM_MODE:
    mean = lambda v: f"{sum(r['s'] for r in v) / len(v):.2f} ({len(v)})" if v else "-"
    rules = {"nothing false": lambda r: r["result"] in ("still_true", "no_such_claim"), "not strictly false": lambda r: r["result"] != "false",
             "opinion, joke or none": lambda r: r["kind"] != "fact", "not the main point": lambda r: not r["central"],
             "nothing false, or not a fact": lambda r: r["result"] in ("still_true", "no_such_claim") or r["kind"] != "fact",
             **{"result " + x: (lambda r, x=x: r["result"] == x) for x in CLAIM["properties"]["result"]["enum"]}, **{"kind " + x: (lambda r, x=x: r["kind"] == x) for x in CLAIM["properties"]["kind"]["enum"]}}
    o = G["ours"]; both = {r["w"] for r in G["high"]} & {r["w"] for r in G["low"]}
    sets = {"high": G["high"], "low": G["low"], "high, writers in both": [r for r in G["high"] if r["w"] in both], "low, writers in both": [r for r in G["low"] if r["w"] in both],
            "ours .7+": [r for r in o if r["s"] >= .7], "ours <.5": [r for r in o if r["s"] < .5]}
    for name, f in rules.items():
        print(f"== {name}: " + " | ".join(f"{g} {sum(map(f, v))}/{len(v)} = {100 * sum(map(f, v)) / max(1, len(v)):.0f}%" for g, v in sets.items()))
        print(f"   our mean rating: these {mean([r for r in o if f(r)])}, the rest {mean([r for r in o if not f(r)])}")
    for r in sorted(o, key=lambda r: r["s"]): print(f"  row {r['i']} {r['s']:.2f} {r['result']} {r['kind']} {r['source']} {'central' if r['central'] else 'side'}")
    raise SystemExit(0)
n = lambda v: [r["need"] for r in v]
print("chance the better-rated note has the higher need:", ci(n(G["high"]), n(G["low"])))
pairs = [(a["need"] > b["need"]) + (a["need"] == b["need"]) / 2 for a in G["high"] for b in G["low"] if a["w"] == b["w"]]
print(f"same, within one writer: {sum(pairs) / max(1, len(pairs)):.3f} ({len(pairs)} pairs)")
o = G["ours"]; print("same, ours, rated .7+ against under .5:", ci(n([r for r in o if r["s"] >= .7]), n([r for r in o if r["s"] < .5])))
rest = G["high"] + G["low"]; print("same, posts without a no-note-needed note against posts with one:", ci(n([r for r in rest if not r["nn"]]), n([r for r in rest if r["nn"]])))
O = {"ours .7+": [r for r in o if r["s"] >= .7], "ours <.5": [r for r in o if r["s"] < .5]}
def line(name, f): print(f"  {name:34}" + " | ".join(f"{g} {100 * sum(map(f, v)) / max(1, len(v)):.0f}% of {len(v)}" for g, v in (("high", G["high"]), ("low", G["low"]), *O.items())))
for t in (20, 30, 40, 50, 60, 70, 80): line(f"need under {t}", lambda r: r["need"] < t)
for k in ("claim_type", "readers_take_it"):
    for x in NEED["properties"][k]["enum"]: line(f"{k}: {x}", lambda r: r[k] == x)
line("not checkable", lambda r: not r["checkable"]); line("not taken as fact", lambda r: r["readers_take_it"] != "as_fact")
