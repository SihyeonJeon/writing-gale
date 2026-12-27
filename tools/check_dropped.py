"""How research on well-chosen posts ended, by the chance the post had when it was picked. Our own log, counts only.

    uv run tools/check_dropped.py data/ledger.jsonl [since]
"""
import json, re, sys
from collections import Counter, defaultdict

since = sys.argv[2] if len(sys.argv) > 2 else "2026-12-19"
by = defaultdict(list)
for line in open(sys.argv[1]):
    if '"seen"' in line or '"feed_observed"' in line or '"run_summary"' in line: continue
    try: r = json.loads(line)
    except ValueError: continue
    if r.get("ts", "") >= since and r.get("test_mode") is not True and r.get("post_id", "-") != "-": by[str(r["post_id"])].append(r)
print("decisions:", dict(Counter(r.get("decision") for v in by.values() for r in v)))
code = lambda s: re.sub(r"https?://\S+|\"[^\"]*\"|'[^']*'|\d+(\.\d+)?", "_", str(s))[:70]
groups = defaultdict(list)
for p, v in by.items():
    if not any(r.get("decision") == "research_completed" for r in v): continue
    c = max((float(r.get("early_chance") or 0) for r in v), default=0)
    groups[">=.3" if c >= .3 else ".14-.3" if c >= .14 else "lower"].append(v)
for g, vs in sorted(groups.items()):
    last = Counter(); why = Counter(); stages = Counter()
    for v in vs:
        ds = [r for r in v if r.get("decision") not in ("picked", "research_started", "post_context")]
        end = next((r for r in ds if r["decision"] == "submitted"), ds[-1]); last[end["decision"]] += 1
        if end["decision"] == "submitted": continue
        why[code(end.get("reason") or end.get("refusal") or end.get("error") or "")] += 1
        t = next((r["validation_trace"] for r in reversed(v) if r.get("validation_trace")), [])
        first = next((x for x in t if x.get("stage") == "draft"), None)
        note = bool(first and ((first.get("response") or {}).get("note_text") or (first.get("response") or {}).get("note")))
        stages[f"{end['decision']}; {'had a draft' if note else 'no draft'}; {sum(x.get('stage') == 'draft' for x in t)} rounds"] += 1
    print(f"\nchance {g}: {len(vs)} posts researched\n  ended", dict(last), "\n  why"); [print("    ", n, k) for k, n in why.most_common(12)]
    print("  trace"); [print("    ", n, k) for k, n in stages.most_common(8)]
