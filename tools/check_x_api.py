"""What X answers to the calls the writer makes: search, and the evaluator on our own notes. Statuses and scores only, no text.

    uv run tools/check_x_api.py data/ledger.jsonl
"""
import json, subprocess, sys, time
from collections import Counter


def call(cmd):
    r = subprocess.run(["xurl", *cmd], capture_output=True, text=True)
    try:
        d = json.loads(r.stdout[: r.stdout.rfind("}") + 1])
    except json.JSONDecodeError:
        return None, "no JSON"
    errs = d.get("errors") or []
    return d, None if r.returncode == 0 and "data" in d else " | ".join(str(d.get(k)) for k in ("status", "title", "detail", "reason") if d.get(k))[:300] + " " + "; ".join(str(e.get("message") or e.get("title"))[:200] for e in errs[:2])


for name, path in (("search, one plain word", "/2/tweets/search/recent?query=nasa&max_results=10"), ("search, two words", "/2/tweets/search/recent?query=nasa%20moon&max_results=10"), ("plain search", "/2/tweets/search/recent?query=from:nasa&max_results=10"),
                   ("search as the tool sends it", "/2/tweets/search/recent?query=from%3Anasa%20-is%3Aretweet&max_results=10&tweet.fields=created_at,author_id,public_metrics"),
                   ("post lookup", "/2/tweets?ids=20")):
    d, err = call([path]); print(name + ":", err or f"ok, {len(d['data'])} posts")
notes = [r for r in map(json.loads, open(sys.argv[1])) if r.get("decision") == "submitted" and r.get("test_mode") is False and r.get("note_text")]
print("evaluator on our notes, oldest to newest:")
for r in notes[:: max(1, len(notes) // 12)] + notes[-3:]:
    t = time.time(); d, err = call(["-X", "POST", "/2/notes/evaluate", "-d", json.dumps({"note_text": r["note_text"], "post_id": r["post_id"]})])
    print(f"  {r['ts'][:10]}: {err or d['data'].get('claim_opinion_score')} ({time.time() - t:.1f}s)")
