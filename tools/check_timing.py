"""When do API note writers reach a post, and where does our own time go?

Joins the ledger (first sight, request growth, submissions, refusals) with the public notes, note status, user
enrollment and note request data. The request data says when each post entered the small, large and XL eligible
feeds. Prints aggregate figures only.

    uv run tools/check_timing.py data/ledger.jsonl [our writer id]
"""
import csv, io, json, os, sys, tempfile, urllib.request, zipfile
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

csv.field_size_limit(10**9)
BASE = "https://ton.twimg.com/birdwatch-public-data/{d:%Y/%m/%d}/{kind}/{kind}-{i:05d}.zip"
own = sys.argv[2] if len(sys.argv) > 2 else ""
START = 1796515200000  # 2026-12-06 UTC
H, NH = "CURRENTLY_RATED_HELPFUL", "CURRENTLY_RATED_NOT_HELPFUL"
made = lambda pid: (int(pid) >> 22) + 1288834974657
ms = lambda iso: datetime.fromisoformat(iso).timestamp() * 1000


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
            print(f"[{kind}: file of {d.date()}]")
            return


def dist(v, unit="min", div=60000):
    v = sorted(x / div for x in v)
    if not v:
        return "n=0"
    q = lambda f: v[min(len(v) - 1, int(f * len(v)))]
    return f"n={len(v)}, p10 {q(.1):.0f}, p25 {q(.25):.0f}, median {q(.5):.0f}, p75 {q(.75):.0f}, p90 {q(.9):.0f} {unit}"


api = {r["participantId"] for r in rows("userEnrollment") if r["enrollmentState"].startswith("api")}
print("API writers enrolled:", len(api))
notes = [r for r in rows("notes") if r["noteAuthorParticipantId"] in api and int(r["createdAtMillis"]) >= START]
ids = {r["noteId"] for r in notes}
status = {r["noteId"]: r["currentStatus"] for r in rows("noteStatusHistory") if r["noteId"] in ids}
feed, header = {}, None
for r in rows("batSignals"):
    header = header or list(r)
    try:
        if made(r["tweetId"]) >= START - 86400000:
            feed[r["tweetId"]] = {k: int(float(r.get(c) or -1)) for k, c in
                                  (("small", "apiSmallFeedEligibleTimestamp"), ("large", "apiLargeFeedEligibleTimestamp"), ("xl", "apiXlFeedEligibleTimestamp"))}
    except (ValueError, TypeError, KeyError):
        continue
print("request data columns:", header)
by_post = defaultdict(list)
for r in notes:
    by_post[r["tweetId"]].append((int(r["createdAtMillis"]), r["noteAuthorParticipantId"], status.get(r["noteId"])))
for v in by_post.values():
    v.sort(key=lambda x: x[0])
last = max(int(r["createdAtMillis"]) for r in notes)
print(f"API notes since Dec 6: {len(notes)} on {len(by_post)} posts, last {datetime.fromtimestamp(last / 1000, timezone.utc):%m-%d %H:%M}")
print("API notes per post:", dict(sorted(Counter(len(v) for v in by_post.values()).items())))

print("\n== feed tiers")
for k in ("small", "large", "xl"):
    print(f"posts ever in {k}: {sum(f[k] > 0 for f in feed.values())}; post age on entry: {dist([f[k] - made(p) for p, f in feed.items() if f[k] > 0])}")
both = [(p, f) for p, f in feed.items() if f["small"] > 0]
for k in ("large", "xl"):
    lead = [f["small"] - f[k] for p, f in both if f[k] > 0]
    print(f"small-feed posts also in {k}: {len(lead)} of {len(both)}; entered {k} earlier by: {dist(lead)}; earlier by 5+ min {sum(x >= 300000 for x in lead)}, 60+ min {sum(x >= 3600000 for x in lead)}")

print("\n== when API writers write")
rec = defaultdict(lambda: [0, 0, 0])
for v in by_post.values():
    for t, w, s in v:
        rec[w][0] += 1; rec[w][1] += s == H; rec[w][2] += s == NH
top = {w for w, _ in sorted(rec.items(), key=lambda x: -x[1][1])[:10]}
for name, sel in (("top 10 by Helpful", lambda w: w in top), ("other", lambda w: w not in top and w != own), ("ours", lambda w: w == own)):
    ns = [(p, t, s) for p, v in by_post.items() for t, w, s in v if sel(w)]
    print(f"{name}: {len(ns)} notes, Helpful {sum(s == H for *_, s in ns)}, Not Helpful {sum(s == NH for *_, s in ns)}")
    print("   post age when written:", dist([t - made(p) for p, t, _ in ns]))
    for k in ("xl", "large", "small"):
        f = [(t - feed[p][k]) for p, t, _ in ns if p in feed and feed[p][k] > 0]
        print(f"   after entry to {k}: {dist(f)}; before entry {sum(x < 0 for x in f)}")
    print(f"   on posts never in small feed: {sum(p in feed and feed[p]['small'] <= 0 for p, *_ in ns)}")
print("per top writer: notes, Helpful, Not Helpful, median min after small entry, share written before small entry or outside it")
for w in sorted(top, key=lambda w: -rec[w][1]):
    f = sorted((t - feed[p]["small"]) / 60000 if feed[p]["small"] > 0 else None or -1e9 for p, v in by_post.items() if p in feed for t, x, _ in v if x == w)
    inside = [x for x in f if x >= 0]
    print(f"   {rec[w]}  {inside[len(inside) // 2] if inside else float('nan'):.0f} min  {sum(x < 0 for x in f) / max(1, len(f)):.0%}")

print("\n== outcome by place among API notes, and by minutes after small-feed entry")
place, delay = defaultdict(Counter), defaultdict(Counter)
for p, v in by_post.items():
    for i, (t, w, s) in enumerate(v):
        if t > last - 2 * 86400000:
            continue
        place[min(i + 1, 6)][s] += 1; place[min(i + 1, 6)]["n"] += 1
        if p in feed and feed[p]["small"] > 0:
            m = (t - feed[p]["small"]) / 60000
            b = next(lab for lim, lab in ((0, "0 before"), (5, "1 0-5"), (15, "2 5-15"), (30, "3 15-30"), (60, "4 30-60"), (180, "5 60-180"), (1e12, "6 180+")) if m < lim)
            delay[b][s] += 1; delay[b]["n"] += 1
for title, tab in (("place", place), ("minutes", delay)):
    for k in sorted(tab):
        c = tab[k]; print(f"   {title} {k}: {c['n']} notes, Helpful {c[H] / c['n']:.1%}, Not Helpful {c[NH] / c['n']:.1%}")

print("\n== our own time")
led = [json.loads(l) for l in open(sys.argv[1]) if l.strip().endswith("}")]
led = [r for r in led if r.get("ts")]
first, reads, snaps = {}, [], defaultdict(list)
for r in led:
    if r["decision"] in ("seen", "feed_observed"):
        t = ms(r["ts"]); reads.append(t)
        snaps[r["post_id"]].append((t, 2 ** float(r.get("demand") or 0) - 1, float(r.get("views_24h") or 0), float(r.get("age_h") or 0)))
        if r["decision"] == "seen":
            first.setdefault(r["post_id"], t)
reads.sort()
recent = [r for r in reads if r > reads[-1] - 4 * 86400000]
gaps = [b - a for a, b in zip(recent, recent[1:]) if b - a > 20000]
print("gaps between feed reads, last 4 days:", dist(gaps), f"; time inside gaps over 10 min: {sum(g for g in gaps if g > 600000) / (recent[-1] - recent[0]):.0%}")
print("first sight after small-feed entry:", dist([t - feed[p]["small"] for p, t in first.items() if p in feed and feed[p]["small"] > 0 and feed[p]["small"] > START + 4 * 86400000]))


def qualifies(p):
    s = snaps[p]; t0, r0 = s[0][0], s[0][1]
    for t, req, v, age in s:
        if age < 8 and req >= 1 - 1e-6 and ((t - t0 <= 7200000 and req - r0 >= 1 - 1e-6) or req >= 4 - 1e-6 or 10 ** v >= 1e6):
            return t
    return None


for kind in ("submitted", "refused as full"):
    st = defaultdict(list); seen_posts = set()
    for r in led:
        full = "number of AI API notes on this post" in str(r.get("error"))
        if r.get("test_mode") is not False or r["post_id"] in seen_posts or not (r["decision"] == "submitted" if kind == "submitted" else full):
            continue
        p, t = r["post_id"], ms(r["ts"]); seen_posts.add(p)
        if p not in first or t < reads[-1] - 7 * 86400000:
            continue
        i = bisect_left(reads, t)
        start = reads[i - 1] if i else t
        st["entry to first sight"] += [first[p] - feed[p]["small"]] if p in feed and feed[p]["small"] > 0 else []
        st["first sight to start of the pass"].append(start - first[p]); st["start of the pass to result"].append(t - start)
        if p in by_post:
            before = [x for x, w, _ in by_post[p] if x < t and w != own]
            st["#API notes before us"].append(len(before) * 60000)
            st["#API notes before our first sight"].append(sum(x < first[p] for x in before) * 60000)
    print(f"{kind}, last 7 days: {len(seen_posts)} posts in all")
    for k, v in st.items():
        print(f"   {k}: {dist(v, 'notes' if k[0] == '#' else 'min')}")

print("\n== posts our rule picks (replay): API notes already there")
pick = [(p, first[p], q) for p in snaps if p in first and first[p] > START + 4 * 86400000 and first[p] < last - 6 * 3600000 and (q := qualifies(p))]
print("picked posts:", len(pick), "; wait from first sight to qualifying:", dist([q - f for _, f, q in pick]))
for label, at in (("first sight", lambda f, q: f), ("qualifying", lambda f, q: q), ("qualifying + 10 min", lambda f, q: q + 600000), ("ever", lambda f, q: 9e15)):
    c = Counter(min(sum(x < at(f, q) and w != own for x, w, _ in by_post.get(p, [])), 8) for p, f, q in pick)
    print(f"   at {label}: " + ", ".join(f"{k}: {c[k]}" for k in sorted(c)))
