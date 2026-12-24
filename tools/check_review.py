"""Does the source review step (src/note_writer/critic.py) tell Helpful notes from Not Helpful ones?

Takes notes by API note writers whose status is settled in the public Community Notes data, equal numbers of each
status, runs the review on each, and prints aggregate figures only. No post or note text is printed.

    uv run tools/check_review.py <notes per status> <file with one writer id per line> [writer id always included]
"""
import csv, html, io, json, math, os, random, subprocess, sys, tempfile, time, urllib.request, zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from agent import backend, tools
from data_models import Media, Post, PostWithContext
from note_writer import write_note
from note_writer.critic import critique
from note_writer.gates import extract_urls, source_sites

tools.REGISTRY.pop("x_search", None)  # it could return the notes already shown on these older posts
csv.field_size_limit(10**9)
BASE = "https://ton.twimg.com/birdwatch-public-data/{d:%Y/%m/%d}/{kind}/{kind}-{i:05d}.zip"
per_status, writers = int(sys.argv[1]), {l.strip() for l in open(sys.argv[2]) if l.strip()}
own = sys.argv[3] if len(sys.argv) > 3 else ""


def rows(kind):
    for back in range(6):
        d, i = datetime.now(timezone.utc) - timedelta(days=back), 0
        while True:
            path = tempfile.mktemp(suffix=".zip")
            try:
                urllib.request.urlretrieve(BASE.format(d=d, kind=kind, i=i), path)
            except Exception:
                break
            with zipfile.ZipFile(path) as z:
                for name in z.namelist():
                    with z.open(name) as f:
                        yield from csv.DictReader(io.TextIOWrapper(f, "utf-8", newline=""), delimiter="\t")
            os.remove(path); i += 1
        if i:
            return


# The evaluator answers only for posts of the last few days, so that comparison takes every writer's recent notes.
recent = len(sys.argv) > 4 and sys.argv[4] == "evaluator"
start = str(int((time.time() - 6 * 86400) * 1000)) if recent else "1793491200000"
if writers == {"api"}: writers = {r["participantId"] for r in rows("userEnrollment") if r["enrollmentState"].startswith("api")}
notes = {r["noteId"]: r for r in rows("notes") if (recent or r["noteAuthorParticipantId"] in writers) and r["createdAtMillis"] >= start
         and r["classification"] == "MISINFORMED_OR_POTENTIALLY_MISLEADING"}
status = {r["noteId"]: r["currentStatus"] for r in rows("noteStatusHistory") if r["noteId"] in notes}
H, NH = "CURRENTLY_RATED_HELPFUL", "CURRENTLY_RATED_NOT_HELPFUL"
random.seed(1)
sample = []
for s in (H, NH):
    ids = sorted(n for n in notes if status.get(n) == s); mine = [n for n in ids if notes[n]["noteAuthorParticipantId"] == own]
    rest = [n for n in ids if n not in mine]; random.shuffle(rest)
    sample += mine + rest[: max(0, per_status - len(mine))]
    print(f"{s}: {len(ids)} notes by {len(writers)} writers, {len(mine)} of them ours")

if len(sys.argv) > 4 and sys.argv[4] == "evaluator":
    # X's own evaluator, the score the writer sees before submitting. No model call and no post lookup.
    from cnapi.evaluate_note import claim_opinion_score
    sample = sorted((n for n in notes if status.get(n) in (H, NH)), key=lambda n: -int(notes[n]["tweetId"]))[:3000]
    print(f"settled notes of the last 6 days: {Counter(status[n] for n in sample)}", flush=True)
    with ThreadPoolExecutor(max_workers=12) as ex:
        got = list(ex.map(lambda n: claim_opinion_score(html.unescape(notes[n]["summary"]), notes[n]["tweetId"]), sample))
    res = [(status[n] == H, x, notes[n]["noteAuthorParticipantId"]) for n, x in zip(sample, got) if x is not None]
    kept = [n for n, x in zip(sample, got) if x is not None]
    h, nh = sorted(x for a, x, _ in res if a), sorted(x for a, x, _ in res if not a)
    print(f"scored {len(res)} of {len(sample)}: Helpful {len(h)}, Not Helpful {len(nh)}")
    if not h or not nh: raise SystemExit("no scores to compare")
    auc = lambda a, b: sum((x > y) + (x == y) / 2 for x in a for y in b) / (len(a) * len(b))
    boot = sorted(auc(random.choices(h, k=len(h)), random.choices(nh, k=len(nh))) for _ in range(300))
    print(f"chance a Helpful note outscores a Not Helpful one: {auc(h, nh):.3f} (95% {boot[7]:.3f}-{boot[292]:.3f})")
    print(f"scored notes by the listed AI writers: {sum(w in writers for *_, w in res)}")
    pairs = [(x > y) + (x == y) / 2 for a, x, w in res if a for b, y, v in res if not b and v == w]
    print(f"same, within one writer: {sum(pairs) / max(1, len(pairs)):.3f} ({len(pairs)} pairs)")
    for q in (.1, .25, .5, .75, .9): print(f"  {int(q * 100)}th percentile: Helpful {h[int(q * len(h))]:.2f} | Not Helpful {nh[int(q * len(nh))]:.2f}")
    for t in (-2.5, -2, -1.5, -1, -.5, 0, .5): print(f"  dropping below {t}: loses {100 * sum(x < t for x in h) / len(h):.0f}% of Helpful, {100 * sum(x < t for x in nh) / len(nh):.0f}% of Not Helpful")
    same = [(x > y) + (x == y) / 2 for (a, x, _), n in zip(res, kept) if a for (b, y, _), m in zip(res, kept) if not b and notes[n]["tweetId"] == notes[m]["tweetId"]]
    print(f"same, on one post: {sum(same) / max(1, len(same)):.3f} ({len(same)} pairs)")
    raise SystemExit(0)

posts = {}
want = sorted({notes[n]["tweetId"] for n in sample})
for k in range(0, len(want), 100):
    out = subprocess.run(["xurl", "/2/tweets?ids=" + ",".join(want[k:k + 100]) + "&tweet.fields=created_at,author_id,note_tweet,referenced_tweets"
                          "&expansions=attachments.media_keys,referenced_tweets.id&media.fields=url,preview_image_url,type"],
                         capture_output=True, text=True).stdout
    d = json.loads(out); inc = d.get("includes", {}); media = {m["media_key"]: m for m in inc.get("media", [])}; refs = {t["id"]: t for t in inc.get("tweets", [])}
    def post(t):
        return Post(post_id=t["id"], author_id=t.get("author_id") or "", created_at=t["created_at"], text=(t.get("note_tweet") or {}).get("text") or t["text"],
                    media=[Media(media_key=m, media_type=media[m]["type"], url=media[m].get("url"), preview_image_url=media[m].get("preview_image_url"))
                           for m in (t.get("attachments") or {}).get("media_keys", []) if m in media])
    for t in d.get("data", []):
        rel = {r["type"]: refs.get(r["id"]) for r in t.get("referenced_tweets") or []}
        posts[t["id"]] = PostWithContext(post=post(t), quoted_post=post(rel["quoted"]) if rel.get("quoted") else None,
                                         in_reply_to_post=post(rel["replied_to"]) if rel.get("replied_to") else None)
print(f"posts still public: {len(posts)} of {len(want)}", flush=True)


FIT = {"type": "object", "additionalProperties": False, "properties": {
    "post_main_point": {"type": "string"},
    "post_kind": {"type": "string", "enum": ["factual_claim", "opinion_or_argument", "joke_or_satire", "personal_story", "question_or_other"]},
    "note_effect": {"type": "string", "enum": ["main_point_false", "side_detail_false", "adds_background", "agrees_with_post"]},
    "main_point_survives": {"type": "boolean"},
    "media_origin": {"type": "boolean"}}}
FIT["required"] = list(FIT["properties"])
FIT_PROMPT = """Read the post and the note written about it. Describe how they relate; do not judge whether the note is good.
- post_main_point: what a reader takes away from the post, in one sentence.
- post_kind: what the post mainly is.
- note_effect: if the note is right, is the post's main point false, is only a side detail false, does the note only add background, or does it agree with the post?
- main_point_survives: if everything in the note is true, can the post's main point still be true?
- media_origin: is the note mainly about where the post's image or video comes from, or whether it is real?

Post:
{post}

Note:
{note}"""


def relate(n):
    """How the note relates to the post, one call without search. The status is not shown to the model."""
    p, r = posts.get(notes[n]["tweetId"]), notes[n]
    if not p:
        return None
    text = html.unescape(r["summary"])
    try:
        v = backend.search_json_response(FIT_PROMPT.format(post=write_note._get_post_with_context_description_for_prompt(p), note=text), FIT,
                                         image_urls=write_note._image_urls(p), search=False)
        age = (int(r["createdAtMillis"]) - ((int(r["tweetId"]) >> 22) + 1288834974657)) / 3.6e6
        return {"H": status[n] == H, "own": r["noteAuthorParticipantId"] == own, "kind": v["post_kind"], "effect": v["note_effect"],
                "survives": v["main_point_survives"], "media": v["media_origin"], "sites": len(source_sites(text, r["tweetId"])), "age": age}
    except Exception as e:
        return {"error": type(e).__name__}


def ci(k, n):
    if not n: return "-"
    p, z = k / n, 1.96; den = 1 + z * z / n; mid = (p + z * z / 2 / n) / den; half = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / den
    return f"{k}/{n} = {100 * p:.0f}% (95% {100 * (mid - half):.0f}-{100 * (mid + half):.0f})"


if len(sys.argv) > 4 and sys.argv[4] == "relate":
    with ThreadPoolExecutor(max_workers=16) as ex:
        res = [r for r in ex.map(relate, sample) if r]
    bad = Counter(r["error"] for r in res if "error" in r); res = [r for r in res if "error" not in r]
    h, nh = [r for r in res if r["H"]], [r for r in res if not r["H"]]
    print(f"classified {len(res)}, errors {dict(bad)}, ${backend.usd():.2f}")
    def line(name, f):
        print(f"{name:38} Helpful {ci(sum(map(f, h)), len(h))} | Not Helpful {ci(sum(map(f, nh)), len(nh))}")
    for k in FIT["properties"]["post_kind"]["enum"]: line("post: " + k, lambda r: r["kind"] == k)
    for k in FIT["properties"]["note_effect"]["enum"]: line("note: " + k, lambda r: r["effect"] == k)
    line("main point survives the note", lambda r: r["survives"]); line("about media origin", lambda r: r["media"]); line("two or more sites", lambda r: r["sites"] >= 2)
    fc = lambda r: r["kind"] == "factual_claim" and r["effect"] == "main_point_false"
    line("factual claim, main point false", fc); line("  and two or more sites", lambda r: fc(r) and r["sites"] >= 2)
    light = lambda r: r["kind"] in ("joke_or_satire", "opinion_or_argument")
    line("joke, satire or opinion", light); line("joke, satire or opinion, and survives", lambda r: light(r) and r["survives"]); line("joke, satire or opinion, or survives", lambda r: light(r) or r["survives"])
    line("survives, media origin left out", lambda r: r["survives"] and not r["media"])
    for lo, hi in ((0, 2), (2, 4), (4, 8), (8, 1e9)): line(f"post age at the note {lo}-{hi if hi < 1e8 else ''}h", lambda r: lo <= r["age"] < hi)
    print("ours: " + "; ".join(f"{'Helpful' if r['H'] else 'Not Helpful'}: {r['kind']}, {r['effect']}" for r in res if r["own"]))
    raise SystemExit(0)


def review(n):
    r = notes[n]; p = posts.get(r["tweetId"])
    if not p:
        return None
    text = html.unescape(r["summary"])
    try:
        v = critique(p, write_note._get_post_with_context_description_for_prompt(p) + write_note._source_context(extract_urls(text), text),
                     text, image_urls=write_note._image_urls(p))
    except Exception as e:
        return {"n": n, "error": type(e).__name__}
    return {"n": n, "H": status[n] == H, "own": r["noteAuthorParticipantId"] == own, "submit": v["submit"], "issues": v["issues"],
            "sup": v["evidence_supported"], "addr": v["claim_addressed"], "sites": len(source_sites(text, r["tweetId"]))}


t0 = time.time()
with ThreadPoolExecutor(max_workers=10) as ex:
    res = [r for r in ex.map(review, sample) if r]
bad = [r for r in res if "error" in r]; res = [r for r in res if "error" not in r]
print(f"reviewed {len(res)}, errors {dict(Counter(r['error'] for r in bad))}, {time.time() - t0:.0f}s, ${backend.usd():.2f}")


h, nh = [r for r in res if r["H"]], [r for r in res if not r["H"]]
for name, f in (("passes the review", lambda r: r["submit"]), ("evidence_supported", lambda r: r["sup"]), ("claim_addressed", lambda r: r["addr"]),
                ("two or more sites", lambda r: r["sites"] >= 2)):
    print(f"{name:20} Helpful {ci(sum(map(f, h)), len(h))} | Not Helpful {ci(sum(map(f, nh)), len(nh))}")
for issue in sorted({i for r in res for i in r["issues"]}):
    print(f"  issue {issue:30} Helpful {sum(issue in r['issues'] for r in h)} | Not Helpful {sum(issue in r['issues'] for r in nh)}")
print("ours: " + ", ".join(f"{'Helpful' if r['H'] else 'Not Helpful'} {'passes' if r['submit'] else 'stopped'}" for r in res if r["own"]))
