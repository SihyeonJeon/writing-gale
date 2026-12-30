"""Do the pages a note links state what it says, and does that go with its rating? Our own notes, counts only.

    uv run tools/check_backing.py data/ledger.jsonl [repeats]
"""
import json, os, subprocess, sys, tempfile, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "src")]
from public_data import load
from agent import backend
from note_writer.gates import extract_urls
from note_writer.support import page_text

REPEATS, T0 = int(sys.argv[2]) if len(sys.argv) > 2 else 2, time.time()
xurl = lambda q: json.loads(subprocess.run(["xurl", q], capture_output=True, text=True).stdout)
sent = {}
for line in open(sys.argv[1]):
    if '"submitted"' not in line: continue
    try: r = json.loads(line)
    except ValueError: continue
    if r.get("decision") == "submitted" and r.get("test_mode") is not True: sent[str(r["note_id"])] = (str(r["post_id"]), r["note_text"])
status, token = {}, ""
while True:
    d = xurl("/2/notes/search/notes_written?test_mode=false&max_results=100&note.fields=id,status" + (f"&pagination_token={token}" if token else ""))
    status.update({n["id"]: n["status"].replace("currently_rated_", "") for n in d.get("data", [])}); token = (d.get("meta") or {}).get("next_token", "")
    if not token: break
sent = {i: v for i, v in sent.items() if i in status}
want = tempfile.mktemp(); open(want, "w").write("\n".join(sent))
by = defaultdict(list)
for r in load("noteRatings", "NR==FNR{w[$1]=1;next} FNR==1||($1 in w)", want, 8)[0]:
    v = {"HELPFUL": 1, "SOMEWHAT_HELPFUL": .5, "NOT_HELPFUL": 0}.get(r["helpfulnessLevel"])
    if v is not None: by[r["noteId"]].append(v)
rate = {i: sum(v) / len(v) for i, v in by.items() if len(v) >= 5}
grp = lambda i: "low" if status[i] == "not_helpful" or rate.get(i, 1) < .5 else "high" if status[i] == "helpful" or rate.get(i, 0) >= .7 else "other"
ids = [i for i in sent if grp(i) != "other"]; post = {}
P = sorted({sent[i][0] for i in ids})
for k in range(0, len(P), 100):
    for t in xurl("/2/tweets?ids=" + ",".join(P[k:k + 100]) + "&tweet.fields=note_tweet").get("data", []): post[t["id"]] = (t.get("note_tweet") or t)["text"]
ids = [i for i in ids if sent[i][0] in post]
print(f"{len(sent)} notes, {Counter(map(grp, ids))} with a rating and a public post, {time.time() - T0:.0f} s", flush=True)
with ThreadPoolExecutor(16) as ex: list(ex.map(page_text, {u for i in ids for u in extract_urls(sent[i][1])[:3]}))
SCHEMA = {"type": "object", "properties": {"reason": {"type": "string"}, "backing": {"type": "string", "enum": ["pages_state_it", "pages_state_part", "pages_do_not_state_it"]}}, "required": ["reason", "backing"], "additionalProperties": False}


def judge(job):
    i, k = job; p, note = sent[i]; text = {u: page_text(u) for u in extract_urls(note)[:3]}
    if not any(text.values()): return i, k, "no page readable"
    shown = "\n\n".join(f"{u}:\n{(t or 'could not be read')[:7000]}" for u, t in text.items())
    try: return i, k, backend.search_json_response(f"A post on X, a note correcting it, and the pages the note links.\n\nPost:\n{post[p]}\n\nNote:\n{note}\n\nPages:\n{shown}\n\nDo the pages themselves state what the note tells readers about this post, or does the note join things no page joins, such as a shared name or a look?", SCHEMA, search=False)["backing"]
    except Exception as e: return i, k, type(e).__name__


with ThreadPoolExecutor(24) as ex: got = list(ex.map(judge, [(i, k) for i in ids for k in range(REPEATS)]))
for k in range(REPEATS):
    for g in ("high", "low"): print(f"run {k + 1} {g}", dict(Counter(b for i, kk, b in got if kk == k and grp(i) == g)))
A = defaultdict(set)
for i, k, b in got: A[i].add(b)
print("changed between runs", sum(len(v) > 1 for v in A.values()), "of", len(A))
for g in ("high", "low"): print("every run says not stated:", g, sum(A[i] == {"pages_do_not_state_it"} for i in ids if grp(i) == g), "of", sum(grp(i) == g for i in ids))
print(f"${backend.usd():.2f}, {time.time() - T0:.0f} s")
