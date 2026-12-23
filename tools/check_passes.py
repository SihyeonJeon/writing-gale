"""Where a pass over the feed spends its minutes: ledger size, time to read it, and gaps between passes. Aggregates only."""
import json, os, sys, time
from collections import Counter
from datetime import datetime
sys.path.insert(0, "src"); os.environ["LEDGER_PATH"] = sys.argv[1]
import ledger
print(f"ledger {os.path.getsize(sys.argv[1]) / 1e6:.0f} MB")
size, n, runs = Counter(), Counter(), []
for line in open(sys.argv[1]):
    r = json.loads(line); size[r["decision"]] += len(line); n[r["decision"]] += 1
    if r["decision"] == "run_summary": runs.append(datetime.fromisoformat(r["ts"]).timestamp())
print("MB by record:", {k: (round(v / 1e6, 1), n[k]) for k, v in size.most_common(6)})
for again in ("first call", "second call"):
    t0 = time.time(); out = []
    for name in ("all_records", "handled_post_ids", "first_seen", "first_seen_requests", "first_seen_records", "latest_feed_observations", "seen_post_ids"):
        t = time.time(); getattr(ledger, name)(); out.append(f"{name} {time.time() - t:.1f}s")
    t = time.time(); ledger.submitted_last_24h(False); out.append(f"submitted_last_24h {time.time() - t:.1f}s")
    print(f"  {again}: {time.time() - t0:.1f}s in all; " + ", ".join(out))
import resource
print(f"peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
print("minutes between the last 40 passes:", [round((b - a) / 60, 1) for a, b in zip(runs[-41:], runs[-40:])])
