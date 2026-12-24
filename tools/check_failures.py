"""How our recent notes stand, and why research ended in an error, a failed check or a refused submission. No post or note text.

    python tools/check_failures.py data/ledger.jsonl
"""
import json, re, subprocess, sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9)); at = lambda r: datetime.fromisoformat(r["ts"]); day = lambda r: at(r).astimezone(KST).strftime("%m-%d")
first, sent, research, bad = {}, [], {}, defaultdict(list)
final = {}
for line in open(sys.argv[1]):
    if '"feed_observed"' in line: continue
    try: r = json.loads(line)
    except json.JSONDecodeError: continue
    d, p = r.get("decision"), r.get("post_id")
    if d == "seen": first.setdefault(p, r)
    if d in ("seen", "run_summary", "qualified", None) or r.get("test_mode") is True: continue
    if d == "research_completed": research[p] = r; continue
    if d == "submitted": sent.append(r)
    if d in ("error", "gate_failed", "submit_error", "evaluator_skip"): bad[d].append(r)
    final[p] = d

live, token = {}, ""
while True:
    out = subprocess.run(["xurl", "/2/notes/search/notes_written?test_mode=false&max_results=100&note.fields=id,info,status" + (f"&pagination_token={token}" if token else "")], capture_output=True, text=True).stdout
    try: d = json.loads(out[: out.rfind("}") + 1])
    except json.JSONDecodeError: print("status call failed"); break
    if "data" not in d: print("status call:", json.dumps(d)[:300]); break
    live.update({n["id"]: n["status"] for n in d["data"]}); token = (d.get("meta") or {}).get("next_token", "")
    if not token: break
if not live:  # X did not answer: the statuses the writer saved last
    import os
    try:
        live = {str(n["id"]): str(n.get("status")) for n in json.load(open("data/outcomes.json")) if n.get("test_mode") is False}
        print("statuses saved by the writer, file time", datetime.fromtimestamp(os.path.getmtime("data/outcomes.json"), KST).strftime("%m-%d %H:%M KST"))
    except (OSError, ValueError) as e: print("no saved statuses:", type(e).__name__)
print(f"== all live notes: {len(live)}", dict(Counter(live.values())))
by = defaultdict(Counter)
for r in sent: by[day(r)][live.get(str(r.get("note_id")), "not listed")] += 1
for k in sorted(by)[-12:]: print(f"  {k} KST: {sum(by[k].values())} notes {dict(by[k])}")
print("== the last three days, one by one")
for r in sent:
    if datetime.now(timezone.utc) - at(r) > timedelta(days=3): continue
    p = r["post_id"]; w = research.get(p, {}); f = first.get(p); tr = w.get("validation_trace") or []
    score = [x.get("score", x.get("claim_opinion_score")) for x in tr if x.get("stage") == "claim_opinion"]
    print(f"  {at(r).astimezone(KST):%m-%d %H:%M} note {r.get('note_id')} {live.get(str(r.get('note_id')), 'not listed')} | pick {w.get('pick')} chance {w.get('early_chance')} | {(at(r) - at(f)).total_seconds() / 60 if f else -1:.1f} min after first sight | lang {(f or {}).get('lang')} requests {2 ** float((f or {}).get('demand') or 0) - 1:.0f} views {10 ** float((f or {}).get('views_24h') or 0):,.0f} | evaluator {score}")

def clean(e):
    e = re.split(r"\| last note|last note:", str(e or ""))[0]
    if m := re.search(r'"detail": *"((?:[^"\\]|\\.)*)"', e): return re.sub(r"\d{6,}", "N", m[1])  # X's own words
    e = re.sub(r"https?://\S+", "URL", e); e = re.sub(r"['\"“‘「][^'\"”’」]{12,}['\"”’」]", "'…'", e); e = re.sub(r"\[[^\]]{8,}\]", "[…]", e)
    return re.sub(r"\d{6,}", "N", re.sub(r"\s+", " ", e))
GATES = (("quote absent", "evidence quote is absent"), ("quote missing", "missing supporting source quote"), ("no evidence", "evidence ledger is empty"), ("one site", "rests on one site"), ("names/numbers", "names/numbers in the note"), ("evaluator", "ClaimOpinion"), ("no tags", "no misleading_tags"), ("too long", "character"))
for d, v in bad.items():
    print(f"== {d}: {len(v)} records on {len({r['post_id'] for r in v})} posts; still the last word on {sum(final[p] == d for p in {r['post_id'] for r in v})}; by day {dict(sorted(Counter(map(day, v)).items()))}")
    c, days = Counter(), defaultdict(set)
    for r in v:
        e = clean(r.get("error"))
        k = ", ".join(sorted({n for n, s in GATES if s in e})) or "other: " + e[14:70] if d in ("gate_failed", "evaluator_skip") else e[:150]
        c[k] += 1; days[k].add(day(r))
    if d == "submit_error":
        posts = defaultdict(list)
        for r in v: posts[r["post_id"]].append(r)
        print("   tries per post:", sorted((len(x) for x in posts.values()), reverse=True), "| last word on those posts:", dict(Counter(final[p] for p in posts)))
    for k, n in c.most_common(14): print(f"   {n:>3} [{min(days[k])}..{max(days[k])}] {k}")
