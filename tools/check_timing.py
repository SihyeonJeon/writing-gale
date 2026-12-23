"""When do API note writers reach a post, and where does our own time go?

Joins the ledger (first sight, request growth, submissions, refusals) with the public notes, note status, user
enrollment and note request data. The request data says when each post entered the small, large and XL eligible
feeds. Prints aggregate figures only.

    uv run tools/check_timing.py data/ledger.jsonl [our writer id]
"""
import csv, io, json, os, sys, tempfile, urllib.request, zipfile
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

csv.field_size_limit(10**9)
BASE = "https://ton.twimg.com/birdwatch-public-data/{d:%Y/%m/%d}/{kind}/{kind}-{i:05d}.zip"
own = sys.argv[2] if len(sys.argv) > 2 else ""
START = 1796515200000  # 2026-12-06 UTC
H, NH = "CURRENTLY_RATED_HELPFUL", "CURRENTLY_RATED_NOT_HELPFUL"
made = lambda pid: (int(pid) >> 22) + 1288834974657
ms = lambda iso: datetime.fromisoformat(iso).timestamp() * 1000


def part(kind, d, i):
    path = tempfile.mktemp(suffix=".zip")
    try:
        urllib.request.urlretrieve(BASE.format(d=d, kind=kind, i=i), path)
        return path
    except Exception:
        return None


def files(kind):
    """The newest day's parts of one kind."""
    for back in range(6):
        d, out = datetime.now(timezone.utc) - timedelta(days=back), []
        while (path := part(kind, d, len(out))):
            out.append(path)
        if out:
            return out, d.date()
    raise SystemExit(f"no {kind} file")


pool = ThreadPoolExecutor(4)
FILES = {k: pool.submit(files, k) for k in ("userEnrollment", "notes", "noteStatusHistory", "batSignals")}


def rows(kind):
    paths, day = FILES[kind].result()
    print(f"[{kind}: file of {day}]")
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                with z.open(name) as f:
                    yield from csv.DictReader(io.TextIOWrapper(f, "utf-8", newline=""), delimiter="\t")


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
                                  (("small", "apiSmallFeedEligibleAtMillis"), ("large", "apiLargeFeedEligibleAtMillis"), ("xl", "apiXlFeedEligibleAtMillis"))}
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
    f = sorted((t - feed[p]["small"]) / 60000 if feed[p]["small"] > 0 else -1e9 for p, v in by_post.items() if p in feed for t, x, _ in v if x == w)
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

print("\n== rules compared: does the post end with a Helpful note, and is a place still open 7 minutes after the pick")
note_post = {}
helped, any_note = set(), set()
for r in rows("notes"):
    if r["tweetId"] in first:
        note_post[r["noteId"]] = r["tweetId"]; any_note.add(r["tweetId"])
for r in rows("noteStatusHistory"):
    if r["noteId"] in note_post and r["currentStatus"] == H:
        helped.add(note_post[r["noteId"]])
lo, hi = START + 4 * 86400000, last - 2 * 86400000
pool_ = [p for p in snaps if p in first and lo < first[p] < hi and snaps[p][0][3] < 8]
days = (hi - lo) / 86400000; mid = (lo + hi) / 2


def when(p, ok):
    return next((x[0] for x in snaps[p] if x[3] < 8 and ok(x, snaps[p][0])), None)


grew = lambda x, a: x[1] >= 1 - 1e-6 and x[0] - a[0] <= 7200000 and x[1] - a[1] >= 1 - 1e-6
seen_now = lambda x, a: x[0] == a[0]
NEW = datetime(2026, 12, 22, 18, tzinfo=timezone.utc).timestamp() * 1000  # the current rule went live
for k in ("small", "large", "xl"):
    v = [first[p] - feed[p][k] for p in first if p in feed and feed[p][k] > 0 and first[p] > lo]
    n = sum(p in feed for p in first if first[p] > lo)
    print(f"posts first seen since Dec 10 that are in the {k} feed data: {len(v)} of {n}; first sight after {k} entry: {dist(v)}; within -10..+10 min {sum(abs(x) <= 600000 for x in v)}")
subs_ts = sorted(ms(r["ts"]) for r in led if r["decision"] == "submitted" and r.get("test_mode") is False)
at_cap = lambda t: sum(t - 86400000 < x <= t for x in subs_ts)
print("posts qualifying since the current rule went live (UTC): qualified, min from first sight, notes in the 24h before, min from qualifying to first result, result")
FINAL = {"submitted", "error", "submit_error", "gate_failed", "evaluator_skip", "prefilter_skip", "duplicate", "post_full", "quota_reached", "NO NOTE NEEDED", "NOT ENOUGH EVIDENCE"}
res = defaultdict(list)
for r in led:
    if r["decision"] in FINAL:
        res[r["post_id"]].append((ms(r["ts"]), "full" if "number of AI API notes" in str(r.get("error")) else r["decision"]))
for p in sorted(snaps, key=lambda p: first.get(p, 0)):
    if p in first and (q := qualifies(p)) and q > NEW:
        rs = [x for x in res[p] if x[0] >= NEW]
        out = f"{(rs[0][0] - q) / 60000:.0f} min, {rs[0][1]}" + (f" x{len(rs)}, last {rs[-1][1]}" if len(rs) > 1 else "") if rs else "never researched"
        print(f"   {datetime.fromtimestamp(q / 1000, timezone.utc):%d %H:%M}, {(q - first[p]) / 60000:.0f}, {at_cap(q)}, {out}")
RULES = {
    "current: growing, 4+, or 1+ with 1M+ views": lambda x, a: grew(x, a) or x[1] >= 4 - 1e-6 or (x[1] >= 1 - 1e-6 and 10 ** x[2] >= 1e6),
    "every post at first sight": seen_now,
    "first sight, 1+ request": lambda x, a: seen_now(x, a) and x[1] >= 1 - 1e-6,
    "first sight, 2+ requests": lambda x, a: seen_now(x, a) and x[1] >= 2 - 1e-6,
    "first sight, 300k+ views": lambda x, a: seen_now(x, a) and 10 ** x[2] >= 3e5,
    "first sight, 1M+ views": lambda x, a: seen_now(x, a) and 10 ** x[2] >= 1e6,
    "first sight, 1+ request and 300k+ views": lambda x, a: seen_now(x, a) and x[1] >= 1 - 1e-6 and 10 ** x[2] >= 3e5,
    "first sight, 1+ request and 1M+ views": lambda x, a: seen_now(x, a) and x[1] >= 1 - 1e-6 and 10 ** x[2] >= 1e6,
    "current, or 1+ with 300k+ views": lambda x, a: grew(x, a) or x[1] >= 4 - 1e-6 or (x[1] >= 1 - 1e-6 and 10 ** x[2] >= 3e5),
    "growing only": grew,
}
print(f"{len(pool_)} posts young at first sight over {days:.1f} days; Helpful-noted {sum(p in helped for p in pool_) / max(1, len(pool_)):.1%}")
for name, ok in RULES.items():
    pk = [(p, t) for p in pool_ if (t := when(p, ok))]
    if not pk:
        continue
    placed = [sum(x < t + 420000 and w != own for x, w, _ in by_post.get(p, [])) for p, t in pk]
    is_open = [n < 3 for n in placed]; h = [p in helped for p, _ in pk]; late = [p in helped for p, t in pk if first[p] > mid]
    waits = sorted((t - first[p]) / 60000 for p, t in pk)
    print(f"   {name}: {len(pk) / days:.0f}/day, Helpful-noted {sum(h) / len(h):.1%} (later half {sum(late) / max(1, len(late)):.1%}), place open {sum(is_open) / len(pk):.0%}, "
          f"no API note yet {sum(n == 0 for n in placed) / len(pk):.0%}, both Helpful-noted and open {sum(a and b for a, b in zip(h, is_open)) / len(pk):.1%}, wait median {waits[len(waits) // 2]:.0f} min")

print("\n== Helpful rate of API notes by minutes from XL-feed entry to the note")
LIMS = ((5, "0-5"), (15, "5-15"), (30, "15-30"), (60, "30-60"), (180, "60-180"), (480, "180-480"), (1e12, "480+"))
for name, sel in (("top 10 writers", lambda w: w in top), ("other writers", lambda w: w not in top and w != own)):
    tab = defaultdict(Counter)
    for p, v in by_post.items():
        for t, w, s in v:
            if sel(w) and t < hi and p in feed and 0 < feed[p]["xl"] <= t:
                b = next(i for i, (lim, _) in enumerate(LIMS) if (t - feed[p]["xl"]) / 60000 < lim)
                tab[b]["n"] += 1; tab[b][s] += 1
    print(f"   {name}: " + "; ".join(f"{LIMS[b][1]} min {tab[b][H] / tab[b]['n']:.1%} H {tab[b][NH] / tab[b]['n']:.1%} NH (n={tab[b]['n']})" for b in sorted(tab)))
print("   on posts the current rule picks, by minutes from qualifying:")
tab = defaultdict(Counter)
for p in pool_:
    if (q := when(p, RULES["current: growing, 4+, or 1+ with 1M+ views"])):
        for t, w, s in by_post.get(p, []):
            if w != own:
                d = (t - q) / 60000
                b = "0 before" if d < 0 else "1 0-30" if d < 30 else "2 30-120" if d < 120 else "3 120+"
                tab[b]["n"] += 1; tab[b][s] += 1
for b in sorted(tab):
    print(f"      {b}: n={tab[b]['n']}, Helpful {tab[b][H] / tab[b]['n']:.1%}, Not Helpful {tab[b][NH] / tab[b]['n']:.1%}")

import random
print("\n== replay with 10 notes per rolling 24 h: which rule and how long a post may wait (20 draws; share = chance that research ends in a note)")
CUR, GROW = RULES["current: growing, 4+, or 1+ with 1M+ views"], RULES["growing only"]
for share in (1.0, 0.4):
    for rname, ok in (("current", CUR), ("growing only", GROW)):
        q = sorted((t, p) for p in pool_ if (t := when(p, ok)))
        for limit in (1e9, 120, 60, 30, 15):
            tot = Counter(); lag = []
            for seed in range(20 if share < 1 else 1):
                rnd = random.Random(seed); done, sent, t, k, wait = set(), [], q[0][0], 0, []
                end = q[-1][0] + 8 * 3600000
                while t < end:
                    while k < len(q) and q[k][0] <= t:
                        wait.append(q[k]); k += 1
                    wait = [x for x in wait if (t - x[0]) / 60000 <= limit and t - made(x[1]) < 8 * 3600000]
                    if not wait and k >= len(q):
                        break
                    sent = [x for x in sent if x > t - 86400000]
                    if wait and len(sent) < 10:
                        x = max(wait, key=lambda x: (GROW is ok or any(grew(o, snaps[x[1]][0]) for o in snaps[x[1]] if o[0] <= t), x[0]))
                        wait.remove(x); t += 420000
                        if rnd.random() < share:
                            if sum(a < t and w != own for a, w, _ in by_post.get(x[1], [])) >= 3:
                                tot["full"] += 1
                            else:
                                sent.append(t); tot["n"] += 1; h_ = x[1] in helped; tot["h"] += h_; tot["late half"] += x[0] > mid; tot["late h"] += h_ and x[0] > mid
                                lag.append((t - x[0]) / 60000)
                    else:
                        t += 60000
            draws = 20 if share < 1 else 1; lag.sort()
            print(f"   share {share}, {rname}, wait up to {'8h' if limit > 1e8 else f'{limit:.0f} min'}: {tot['n'] / draws / days:.1f} notes/day, on Helpful-noted posts {tot['h'] / max(1, tot['n']):.1%} "
                  f"(later half {tot['late h'] / max(1, tot['late half']):.1%}) = {tot['h'] / draws / days:.2f}/day, refused as full {tot['full'] / draws / days:.1f}/day, delay median {lag[len(lag) // 2] if lag else 0:.0f}, p90 {lag[int(.9 * len(lag))] if lag else 0:.0f} min")

print("\n== replay: clock from first sight, and filling free places with fresh posts that have a request")
CLOCK = [(5, .073), (15, .082), (30, .060), (60, .065), (120, .052), (240, .036), (1e12, .009)]  # other writers' Helpful rate by minutes from entry, first 50 notes
speed = lambda m: next(r for lim, r in CLOCK if m < lim) / .07
q1 = sorted((t, p, 1) for p in pool_ if (t := when(p, CUR)))
q2 = sorted((t, p, 0) for p in pool_ if (t := when(p, lambda x, a: x[1] >= 1 - 1e-6 and x[0] - a[0] <= 3600000)))
for share in (0.25, 0.5):
    for main_limit in (120, 240):
        for label, fill, reserve in (("no fill", 0, 0), ("fill 30 min, keep 5", 30, 5), ("fill 30 min, keep 3", 30, 3), ("fill 30 min, keep 1", 30, 1)):
            events = sorted(q1 + (q2 if fill else [])); tot = Counter(); val = 0.0
            for seed in range(20):
                rnd = random.Random(seed); used, sent, wait, k, t = set(), [], [], 0, events[0][0]
                while t < events[-1][0] + 4 * 3600000:
                    while k < len(events) and events[k][0] <= t:
                        wait.append(events[k]); k += 1
                    wait = [x for x in wait if x[1] not in used and (t - first[x[1]]) / 60000 <= (main_limit if x[2] else fill) and t - made(x[1]) < 8 * 3600000]
                    sent = [x for x in sent if x > t - 86400000]; free = 10 - len(sent)
                    can = [x for x in wait if free > (0 if x[2] else reserve)]
                    if not can:
                        t += 60000; continue
                    x = max(can, key=lambda x: (x[2], x[0])); used.add(x[1]); t += 420000
                    if rnd.random() < share and sum(a < t and w != own for a, w, _ in by_post.get(x[1], [])) < 3:
                        h_ = x[1] in helped; sent.append(t); tot["n"] += 1; tot["h"] += h_; tot["main"] += x[2]; tot["lh"] += h_ and x[0] > mid; tot["ln"] += x[0] > mid; val += h_ * speed((t - first[x[1]]) / 60000)
            print(f"   share {share}, picks up to {main_limit} min after first sight, {label}: {tot['n'] / 20 / days:.1f} notes/day ({tot['main'] / max(1, tot['n']):.0%} picks), Helpful-noted {tot['h'] / max(1, tot['n']):.1%} "
                  f"(later half {tot['lh'] / max(1, tot['ln']):.1%}), {tot['h'] / 20 / days:.2f}/day, weighted by speed {val / 20 / days:.2f}/day")
