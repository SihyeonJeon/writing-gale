"""Live notes per scoring week (from Saturday), and ratings by whether a note links to x.com. Aggregates only.

    uv run tools/check_week.py data/outcomes.json
"""
import json, re, sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

start = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)
week, x = Counter(), defaultdict(Counter)
for n in json.load(open(sys.argv[1])):
    if n.get("test_mode", True): continue
    t = datetime.fromtimestamp(((int(n["id"]) >> 22) + 1288834974657) / 1000, timezone.utc)
    week[(t - start) // timedelta(days=7)] += 1
    s = str(n.get("status") or "").lower(); sites = re.findall(r"https?://(?:www\.|mobile\.)?([^/\s]+)", (n.get("info") or {}).get("text") or "")
    k = "only x.com" if sites and all(u in ("x.com", "twitter.com") for u in sites) else "x.com and others" if any(u in ("x.com", "twitter.com") for u in sites) else "no x.com"
    x[k]["NH" if "not_helpful" in s else "H" if "currently_rated_helpful" in s else "open"] += 1
print("notes per scoring week (0 = first; -1 = before):", dict(sorted(week.items()))); print({k: dict(v) for k, v in x.items()})
