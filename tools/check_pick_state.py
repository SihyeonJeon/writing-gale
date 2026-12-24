"""What the feed showed when each live note went out: requests, views, age, pick reason. Counts per note id, no text.

    python tools/check_pick_state.py data/ledger.jsonl
"""
import json, sys
from datetime import datetime
last, first, picked = {}, {}, {}
for line in open(sys.argv[1]):
    try: r = json.loads(line)
    except json.JSONDecodeError: continue
    d, p = r.get("decision"), r.get("post_id")
    if r.get("test_mode") is True: continue
    if d in ("seen", "feed_observed"):
        first.setdefault(p, r["ts"]); last.setdefault(p, {}).update({k: r[k] for k in ("demand", "views_24h", "lang", "age_h", "requests") if r.get(k) is not None})
        if d == "seen" and "demand" in r: last[p].setdefault("demand_first", r["demand"])
    elif d == "research_completed": picked[p] = r.get("pick")
    elif d == "submitted":
        s = last.get(p, {}); print("NOTE", json.dumps({"id": str(r.get("note_id")), "post": p, "ts": r["ts"][:16], "pick": picked.get(p), "wait_min": round((datetime.fromisoformat(r["ts"]) - datetime.fromisoformat(first[p])).total_seconds() / 60) if p in first else None, **s}))
