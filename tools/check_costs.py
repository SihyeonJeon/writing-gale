"""Where the model spend goes and whether what is known before submitting predicts the rating. Aggregates only, no text.

    uv run tools/check_costs.py data/ledger.jsonl data/outcomes.json [days]
"""
import json, re, sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from statistics import mean, median

since = datetime.now(timezone.utc) - timedelta(days=float(sys.argv[3]) if len(sys.argv) > 3 else 14)
day, runs, ends, score, sub, rounds = defaultdict(Counter), [], {}, {}, {}, {}
for line in open(sys.argv[1]):
    try:
        r = json.loads(line); ts = datetime.fromisoformat(r["ts"])
    except (json.JSONDecodeError, KeyError, ValueError):
        continue
    if r.get("test_mode") is not False:
        continue
    d, p = r["decision"], str(r.get("post_id"))
    if d == "run_summary":
        c = day[f"{ts:%m-%d}"]; c["usd"] += r.get("llm_usd") or 0; c["calls"] += r.get("llm_calls") or 0; c["researched"] += r.get("processed") or 0; c["submitted"] += r.get("submitted") or 0
    elif d == "research_completed":
        for t in r["validation_trace"]:
            if t["stage"] == "claim_opinion": score[p] = t["score"]
            if t["stage"] == "draft": rounds[p] = t["round"]
        if ts >= since: runs.append((p, ts, r["validation_trace"]))
    elif d not in ("seen", "feed_observed", "qualified"):
        ends[p] = d
        if d == "submitted": sub[str(r.get("note_id"))] = p
print("day    usd  $/researched calls/researched researched submitted")
for k in sorted(day)[-14:]:
    c = day[k]; n = c["researched"] or 1
    print(f"{k} {c['usd']:.3f} {c['usd']/n:.4f} {c['calls']/n:.1f} {c['researched']} {c['submitted']}")

calls, hosts, tools, errs, dup = defaultdict(list), Counter(), Counter(), Counter(), 0
why = Counter()
for p, _, trace in runs:
    n = 0
    for t in trace:
        if t["stage"] != "draft": continue
        h = t["response"].get("_hosts") or []; n += len(h); hosts.update(x or "?" for x in h)
        seen = set()
        for u in t["response"].get("_tool_trace") or []:
            tools[u["tool"]] += 1; errs[u["tool"]] += bool(u["error"])
            if u["error"]:  # the kind of error only: the full text can hold the query
                e = str(u["error"]); why[(u["tool"], e.split(":")[0][:40], " ".join(re.findall(r"exit status \d+|HTTP \d{3}|\b[45]\d\d\b", e)[:2]))] += 1
            key = (u["tool"], json.dumps(u["args"], sort_keys=True)); dup += key in seen; seen.add(key)
    calls[ends.get(p, "?")].append(n)
total = sum(sum(v) for v in calls.values()) or 1
print("share of model calls by how the post ended:")
for k, v in sorted(calls.items(), key=lambda x: -sum(x[1])):
    print(f"  {k}: {len(v)} researched, {mean(v):.1f} calls each, {100*sum(v)/total:.0f}% of calls")
print("again on the same post:", len(runs) - len({p for p, *_ in runs}))
print("hosts:", hosts.most_common()); print("tools:", {k: f"{n} ({errs[k]} errors)" for k, n in tools.most_common()}, "repeated calls:", dup)
print("tool errors:", why.most_common(15))

groups = defaultdict(list)
for n in json.load(open(sys.argv[2])):
    if n.get("test_mode", True): continue
    s = str(n.get("status") or "").lower(); lab = "NH" if "not_helpful" in s else "H" if "currently_rated_helpful" in s else "open"
    p = sub.get(str(n.get("id")))
    groups[lab].append((score.get(p), rounds.get(p)))
print("live notes, by rating so far:")
for k, v in groups.items():
    x = sorted(a for a, _ in v if a is not None)
    print(f"  {k}: {len(v)} notes, evaluator score median {median(x) if x else None}, below 0: {sum(a < 0 for a in x)}/{len(x)}, repaired: {sum(b == 1 for _, b in v)}/{sum(b is not None for _, b in v)}" + (f", scores {[round(a, 2) for a in x]}" if k != "open" else ""))
