"""How fast is fast enough? On feed posts: when other API writers' notes arrive, how many places are left, and what a
minute costs. Then our own live minutes by why the post was picked. Aggregates only.
    python tools/check_race.py data/ledger.jsonl <our writer id>
"""
import csv, io, json, math, sys, tempfile, urllib.request, zipfile
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
sys.path.insert(0, "src")
from selection import early_chance

csv.field_size_limit(10**9); own = sys.argv[2]
BASE = "https://ton.twimg.com/birdwatch-public-data/{d:%Y/%m/%d}/{kind}/{kind}-{i:05d}.zip"
H, NH = "CURRENTLY_RATED_HELPFUL", "CURRENTLY_RATED_NOT_HELPFUL"
at = lambda r: datetime.fromisoformat(r["ts"]); ts = lambda r: at(r).timestamp()
med = lambda v: sorted(v)[len(v) // 2] if v else float("nan")


def files(kind):
    for back in range(6):
        d, out = datetime.now(timezone.utc) - timedelta(days=back), []
        while True:
            path = tempfile.mktemp(suffix=".zip")
            try: urllib.request.urlretrieve(BASE.format(d=d, kind=kind, i=len(out)), path)
            except Exception: break
            out.append(path)
        if out: return out
    raise SystemExit("no " + kind)


pool = ThreadPoolExecutor(4); F = {k: pool.submit(files, k) for k in ("userEnrollment", "notes", "noteStatusHistory", "batSignals")}
def rows(kind):
    for p in F[kind].result():
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                with z.open(n) as f: yield from csv.DictReader(io.TextIOWrapper(f, "utf-8", newline=""), delimiter="\t")


first, snaps, picked, sent, tried = {}, defaultdict(list), {}, {}, defaultdict(list)
for line in open(sys.argv[1]):
    try: r = json.loads(line)
    except json.JSONDecodeError: continue
    d, p = r.get("decision"), r.get("post_id")
    if d == "seen": first.setdefault(p, r)
    if d in ("seen", "feed_observed") and p in first: snaps[p].append(r)
    elif d == "research_completed" and r.get("pick"): picked[p] = r
    elif d == "submitted" and not r.get("test_mode"): sent[p] = r
    if d not in ("seen", "feed_observed", "run_summary", "qualified", None) and not r.get("test_mode"): tried[p].append(d)
api = {r["participantId"] for r in rows("userEnrollment") if r["enrollmentState"].startswith("api")}
notes = [r for r in rows("notes") if r["tweetId"] in first and r["noteAuthorParticipantId"] in api and r["noteAuthorParticipantId"] != own]
last = max(int(r["createdAtMillis"]) for r in notes) / 1000; ids = {r["noteId"] for r in notes}
st = {r["noteId"]: r["currentStatus"] for r in rows("noteStatusHistory") if r["noteId"] in ids}
feed = {r["tweetId"]: float(r.get("apiXlFeedEligibleAtMillis") or -1) / 1000 for r in rows("batSignals") if r["tweetId"] in first}
by = defaultdict(list)
for r in notes: by[r["tweetId"]].append((int(r["createdAtMillis"]) / 1000, st.get(r["noteId"])))
for v in by.values(): v.sort()

def chance(p):
    a = first[p]; s = [r for r in snaps[p] if 200 < ts(r) - ts(a) <= 400]
    if not s: return 0
    return early_chance(s[0].get("post_public_metrics") or {}, 2 ** float(s[0].get("demand") or 0) - 1, a, at(s[0])) or 0
P = [p for p in first if float(first[p].get("age_h") or 99) < 8 and ts(first[p]) < last - 86400]; C = {p: chance(p) for p in P}
E = [p for p in P if C[p] >= .14]; lag = [(ts(first[p]) - feed[p]) / 60 for p in P if feed.get(p, -1) > 0]
print(f"{len(P)} posts under 8h; from feed entry to our first sight, min: median {med(lag):.1f}, p75 {sorted(lag)[int(.75 * len(lag))]:.1f}")
for name, G in (("every post", P), (f"posts the early signal picks ({len(E)})", E), ("posts that got a Helpful API note", [p for p in P if any(s == H for _, s in by[p])])):
    print(f"\n{name}: other API writers' notes already there, minutes after our first sight")
    for m in (0, 1, 2, 3, 5, 7, 9, 15, 30, 60):
        n = [bisect_right([t for t, _ in by[p]], ts(first[p]) + m * 60) for p in G]
        print(f"   {m:>2} min: none {sum(x == 0 for x in n) / len(n):.0%}, one {sum(x == 1 for x in n) / len(n):.0%}, two {sum(x == 2 for x in n) / len(n):.0%}, full {sum(x >= 3 for x in n) / len(n):.0%}")

print("\nHelpful share of API notes on the early-signal posts (settled), by minutes after our first sight and by order")
old = lambda t: t < last - 3 * 86400; edges = (-1e9, 0, 2, 4, 7, 10, 15, 30, 60, 240, 1e9)
for G, nm in ((E, "early-signal posts"), (P, "every post")):
    A = [((t - ts(first[p])) / 60, i, s) for p in G for i, (t, s) in enumerate(by[p]) if old(t)]
    print(f"  {nm}: " + "; ".join(f"{'before' if a < -9 else a}-{b if b < 1e6 else ''} min {sum(s == H for m, _, s in g) / len(g):.0%} (n={len(g)})" for a, b in zip(edges, edges[1:]) if (g := [x for x in A if a <= x[0] < b])))
    print("     order: " + "; ".join(f"{k + 1}: {sum(s == H for s in g) / len(g):.0%} (n={len(g)})" for k in range(4) if (g := [s for _, i, s in A if i == k])))

print("\n== our own live minutes since the early signal went in")
for k in ("early", "requests", "reach", "fill"):
    v = [p for p, r in picked.items() if r["pick"] == k and p in first]; w = [p for p in v if p in sent]
    print(f"  {k}: researched {len(v)}, submitted {len(w)}; min from first sight to pick {med([picked[p]['waited_min'] for p in v]):.1f}, to research done {med([(ts(picked[p]) - ts(first[p])) / 60 for p in v]):.1f}, to submitted {[round((ts(sent[p]) - ts(first[p])) / 60, 1) for p in w]}; other outcomes {dict(Counter(tried[p][-1] for p in v if p not in sent))}")
now = datetime.now(timezone.utc).timestamp(); T = sorted({round(ts(r)) for v in snaps.values() for r in v if now - ts(r) < 43200})
print("  submitted in the last 24 hours:", sum(now - ts(r) < 86400 for r in sent.values()), "; seconds between feed reads that found something, median:", med([b - a for a, b in zip(T, T[1:]) if b - a > 20]))
since = datetime(2026, 12, 23, 16, 5, tzinfo=timezone.utc).timestamp()  # research beside the feed reads starts here
print("\n== every pick since the feed is read during research: reason, early chance, minutes from first sight to pick and to research done, research minutes, outcome, seconds at each stage")
for p, r in sorted(picked.items(), key=lambda x: ts(x[1])):
    if ts(r) < since or p not in first: continue
    done_ = (ts(r) - ts(first[p])) / 60; stages = {}
    for x in r.get("validation_trace") or []:
        if x.get("at_s") is not None: stages[x["stage"]] = round(x["at_s"])
    print(f"  {r['ts'][11:16]} {r['pick']} {r.get('early_chance')} pick {r['waited_min']:.1f} done {done_:.1f} research {done_ - r['waited_min']:.1f} {'submitted' if p in sent else tried[p][-1] if tried[p] else '-'} {stages}")

print("\n== what became of the posts we left without a note? posts under 8h at first sight, by our last decision; Helpful = any writer's note on the post")
got, any_ = defaultdict(set), set(); nn = {}
for r in rows("notes"):
    if r["tweetId"] in first and r["noteAuthorParticipantId"] != own: nn[r["noteId"]] = r["tweetId"]; any_.add(r["tweetId"])
for r in rows("noteStatusHistory"):
    if r["noteId"] in nn: got[r["currentStatus"]].add(nn[r["noteId"]])
settled = [p for p in P if ts(first[p]) < last - 3 * 86400]
groups = defaultdict(list)
for p in settled: groups["submitted" if p in sent else str(tried[p][-1]) if tried[p] else "never researched"].append(p)
share = lambda g, s: f"{sum(p in s for p in g)}/{len(g)} = {sum(p in s for p in g) / len(g):.0%}"
for k, g in sorted(groups.items(), key=lambda x: -len(x[1])):
    if len(g) < 5: continue
    e = [p for p in g if C[p] >= .14]
    print(f"  {k[:40]}: any other note {share(g, any_)}, Helpful {share(g, got[H])}, Not Helpful {share(g, got[NH])}" + (f"; over the early line: Helpful {share(e, got[H])}" if e else ""))
no = [p for p in groups.get("NO NOTE NEEDED", [])]
for d in sorted({first[p]["ts"][:10] for p in no}): g = [p for p in no if first[p]["ts"][:10] == d]; print(f"    NO NOTE NEEDED, first seen {d}: Helpful {share(g, got[H])}")
