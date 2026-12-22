"""Which feed signals go with a post later carrying a Helpful note.

Reads the `seen` records of the ledger (the ranking inputs logged when a post first showed up in our feed)
and the public Community Notes data, labels each post by whether any note on it is currently rated Helpful,
and prints aggregate figures only: sample sizes, AUC per signal, and a logistic fit checked on the later
part of the period. No post or note text is read or printed.

    uv run --with scikit-learn --with numpy tools/fit_selection.py data/ledger.jsonl
"""
import csv, io, json, math, sys, urllib.request, zipfile, tempfile
from datetime import datetime, timedelta, timezone

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

csv.field_size_limit(10**9)
BASE = "https://ton.twimg.com/birdwatch-public-data/{d:%Y/%m/%d}/{kind}/{kind}-00000.zip"


def fetch(kind):
    """Every part (-00000, -00001, ...) of the newest daily file of this kind: [paths], date."""
    for back in range(6):
        d = datetime.now(timezone.utc) - timedelta(days=back)
        paths = []
        while True:
            path = tempfile.mktemp(suffix=".zip")
            try:
                urllib.request.urlretrieve(BASE.format(d=d, kind=kind).replace("-00000.zip", f"-{len(paths):05d}.zip"), path)
            except Exception:
                break
            paths.append(path)
        if paths:
            return paths, d.date()
    raise SystemExit(f"no {kind} file in the last 6 days")
def rows(paths):
    for path in paths:
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                with z.open(name) as f:
                    yield from csv.DictReader(io.TextIOWrapper(f, "utf-8", newline=""), delimiter="\t")


first, obs, snaps = {}, {}, {}
for line in open(sys.argv[1]):
    try:
        r = json.loads(line)
    except json.JSONDecodeError:
        continue
    if r.get("decision") == "seen" and r.get("post_id") not in first:
        first[r["post_id"]] = r
    if r.get("decision") in ("seen", "feed_observed") and r.get("post_id"):
        obs.setdefault(r["post_id"], []).append((r["ts"], float(r.get("demand") or 0), float(r.get("age_h") or 0)))
        if float(first.get(r["post_id"], r).get("age_h") or 0) < 8:  # full snapshots only for posts young at first sight
            m_ = r.get("post_public_metrics") or {}
            snaps.setdefault(r["post_id"], []).append((datetime.fromisoformat(r["ts"]).timestamp(), float(r.get("demand") or 0),
                                                       float(r.get("age_h") or 0), float(m_.get("impression_count") or 0), float(m_.get("quote_count") or 0)))
print(f"posts first seen in our feed: {len(first)}, from {min(r['ts'] for r in first.values())[:10]} to {max(r['ts'] for r in first.values())[:10]}")

# Supply and feed delay, from every post first seen (no outcome needed).
from collections import Counter, defaultdict
ages = sorted(float(r.get("age_h") or 0) for r in first.values())
q = lambda f: ages[min(len(ages) - 1, int(f * len(ages)))]
print(f"post age when it first reached our feed, h: p10 {q(.1):.1f}, p25 {q(.25):.1f}, median {q(.5):.1f}, p75 {q(.75):.1f}, p90 {q(.9):.1f}")
req_of = lambda r: 2 ** float(r.get("demand") or 0) - 1
bands = [2, 4, 8, 16, 32]
per_day = defaultdict(Counter)
per_hour = Counter()
for r in first.values():
    if float(r.get("age_h") or 0) >= 8:
        continue
    day_, n = r["ts"][:10], req_of(r)
    per_day[day_]["under 8h"] += 1
    for b in bands:
        if n >= b - 0.01:
            per_day[day_][b] += 1
    if n >= 8 - 0.01:
        per_hour[int(r["ts"][11:13])] += 1
print("posts under 8h old when first seen, per UTC day, by note requests at first sight (>=):")
print("  day          under8h " + " ".join(f"{b:>5}" for b in bands))
for day_ in sorted(per_day):
    c = per_day[day_]
    print(f"  {day_}  {c['under 8h']:>7} " + " ".join(f"{c[b]:>5}" for b in bands))
print("posts with >=8 requests under 8h, by UTC hour first seen: " + ", ".join(f"{h}:{per_hour[h]}" for h in range(24)))
authors = Counter(r.get("author_id") for r in first.values() if r.get("author_id"))
print(f"authors: {len(authors)}; seen 2+ times {sum(1 for v in authors.values() if v >= 2)}, 5+ times {sum(1 for v in authors.values() if v >= 5)}; "
      f"posts from 5+ authors {sum(v for v in authors.values() if v >= 5)} of {len(first)}")

# Speed: minutes from a post's first sight in our feed to our note on it (live notes), by day of submission.
subs = defaultdict(list)
for line in open(sys.argv[1]):
    try:
        r = json.loads(line)
    except json.JSONDecodeError:
        continue
    if r.get("decision") == "submitted" and r.get("test_mode") is False and r.get("post_id") in first:
        t0, t1 = datetime.fromisoformat(first[r["post_id"]]["ts"]), datetime.fromisoformat(r["ts"])
        posted = datetime.fromtimestamp(((int(r["post_id"]) >> 22) + 1288834974657) / 1000, timezone.utc)
        subs[r["ts"][:10]].append(((t1 - t0).total_seconds() / 60, (t1 - posted).total_seconds() / 3600))
print("live notes: minutes from first sight in the feed to submission (median, min-max) and post age at submission, by day:")
for d_ in sorted(subs):
    w = sorted(x[0] for x in subs[d_]); a = sorted(x[1] for x in subs[d_])
    print(f"  {d_}: {len(w)} notes, wait median {w[len(w) // 2]:.0f} min ({w[0]:.0f}-{w[-1]:.0f}), "
          f"within 15 min {sum(x <= 15 for x in w)}, within 60 min {sum(x <= 60 for x in w)}; post age median {a[len(a) // 2]:.1f}h")

notes_path, day = fetch("notes")
note_post, noted = {}, {}
for r in rows(notes_path):
    if r["tweetId"] in first:
        note_post[r["noteId"]] = r["tweetId"]
        noted[r["tweetId"]] = noted.get(r["tweetId"], 0) + 1
helpful, unhelpful, note_status = set(), set(), {}
for r in rows(fetch("noteStatusHistory")[0]):
    if r["noteId"] not in note_post:
        continue
    note_status[r["noteId"]] = r["currentStatus"]
    if r["currentStatus"] == "CURRENTLY_RATED_HELPFUL":
        helpful.add(note_post[r["noteId"]])
    elif r["currentStatus"] == "CURRENTLY_RATED_NOT_HELPFUL":
        unhelpful.add(note_post[r["noteId"]])
# Posts seen in the last days before the data date have not had time to be rated (second argument, default 2).
cut = datetime.combine(day, datetime.min.time(), timezone.utc) - timedelta(days=float(sys.argv[2]) if len(sys.argv) > 2 else 2)
posts = sorted((r for r in first.values() if datetime.fromisoformat(r["ts"]) < cut), key=lambda r: r["ts"])
y = np.array([r["post_id"] in helpful for r in posts], dtype=int)
print(f"public data of {day}; posts seen before {cut.date()}: {len(posts)}, with any note {sum(r['post_id'] in noted for r in posts)}, "
      f"with a Helpful note {y.sum()} ({100 * y.mean() if len(y) else 0:.1f}%)")

# Does an author's earlier record predict the next post? Counted only from that author's earlier posts.
prev = defaultdict(lambda: [0, 0])
auth_prior, auth_seen = [], []
for r, lab in zip(posts, y):
    a = prev[r.get("author_id")]
    auth_prior.append(a[1] / a[0] if a[0] else -1); auth_seen.append(a[0])
    a[0] += 1; a[1] += int(lab)
auth_prior, auth_seen = np.array(auth_prior), np.array(auth_seen)
for lo, hi, label in [(0, 1, "author not seen before"), (1, 1e9, "author seen before")]:
    sel = (auth_seen >= lo) & (auth_seen < hi)
    if sel.sum(): print(f"  {label}: {sel.sum()} posts, {100 * y[sel].mean():.1f}% Helpful")
sel = auth_seen >= 1
for cond, label in [(auth_prior[sel] > 0, "author had a Helpful-noted post before"), (auth_prior[sel] == 0, "author had none before")]:
    if cond.sum(): print(f"  {label}: {cond.sum()} posts, {100 * y[sel][cond].mean():.1f}% Helpful")
if len(posts) < 200 or y.sum() < 20:
    raise SystemExit("too few rated posts to fit")
lg = lambda v: math.log10(1 + max(0.0, float(v or 0)))
def feats(r):
    m, a = r.get("post_public_metrics") or {}, r.get("author_public_metrics") or {}
    return {
        "requests (log2)": float(r.get("demand") or 0), "age at first sight, h (log)": lg(r.get("age_h")),
        "media": float((r.get("media") or 1) > 1), "topic weight": float(r.get("topic") or 1), "checkable weight": float(r.get("checkable") or 1),
        "engagement per hour (log)": float(r.get("spread") or 0), "impressions (log)": lg(m.get("impression_count")),
        "likes (log)": lg(m.get("like_count")), "reposts (log)": lg(m.get("retweet_count")), "replies (log)": lg(m.get("reply_count")),
        "quotes (log)": lg(m.get("quote_count")), "bookmarks (log)": lg(m.get("bookmark_count")), "author followers (log)": lg(a.get("followers_count")),
        "requests per hour of age (log)": lg((2 ** float(r.get("demand") or 0) - 1) / max(float(r.get("age_h") or 0), 0.25)),
        # X's ranking weights (xai-org/x-algorithm vm-ranker/params.rs): quote 7, reply 5, repost 1, like 0.708.
        "x-weighted engagement per hour (log)": lg((7 * float(m.get("quote_count") or 0) + 5 * float(m.get("reply_count") or 0)
                                                    + float(m.get("retweet_count") or 0) + 0.708 * float(m.get("like_count") or 0))
                                                   / max(float(r.get("age_h") or 0), 0.5)),
        # X's popular-post projection of views at 24h (home-mixer/util/popular_posts.rs).
        "projected 24h views (log)": lg(float(m.get("impression_count") or 0) * (1 - 2 ** (-24 / 8))
                                        / (1 - 2 ** (-max(float(r.get("age_h") or 0), 0.5) / 8))),
        "quotes per hour (log)": lg(float(m.get("quote_count") or 0) / max(float(r.get("age_h") or 0), 0.5)),
        "impressions per hour (log)": lg(float(m.get("impression_count") or 0) / max(float(r.get("age_h") or 0), 0.5)),
        "request gain within 2h of first sight": gain(r),
    }
def gain(r):
    """Requests added between first sight and the last observation within the next two hours (0 if none)."""
    o = sorted(obs.get(r["post_id"], [])); t0 = datetime.fromisoformat(o[0][0]); n0 = 2 ** o[0][1] - 1
    later = [2 ** d - 1 for ts, d, _ in o[1:] if (datetime.fromisoformat(ts) - t0).total_seconds() <= 7200]
    return max(later[-1] - n0, 0.0) if later else 0.0
F = [feats(r) for r in posts]; names = list(F[0]); X = np.array([[f[n] for n in names] for f in F])
cur = np.array([float(r.get("score") or 0) for r in posts])
k = int(len(posts) * 0.7); tr, te = slice(0, k), slice(k, None)
print(f"\nlater 30% of the period ({len(posts) - k} posts, {y[te].sum()} with a Helpful note)")
def lift(s, frac=0.1):
    top = np.argsort(-s)[: max(1, int(len(s) * frac))]; return y[te][top].mean() / max(y[te].mean(), 1e-9)
print(f"{'signal':32} AUC   lift in top 10%")
print(f"{'current ranking score':32} {roc_auc_score(y[te], cur[te]):.3f} {lift(cur[te]):.2f}")
for i, n in enumerate(names):
    print(f"{n:32} {roc_auc_score(y[te], X[te, i]):.3f} {lift(X[te, i]):.2f}")
print("\ncandidate scores (fixed formulas, no fitting):")
ix = {n: i for i, n in enumerate(names)}
zs = StandardScaler().fit(X[tr])
Z = zs.transform(X)
for label, cols in [("requests + quotes/h", ["requests (log2)", "quotes per hour (log)"]),
                    ("requests + x-weighted/h", ["requests (log2)", "x-weighted engagement per hour (log)"]),
                    ("requests + projected views", ["requests (log2)", "projected 24h views (log)"]),
                    ("requests + quotes/h + projected views", ["requests (log2)", "quotes per hour (log)", "projected 24h views (log)"]),
                    ("requests + quotes/h + bookmarks - age", ["requests (log2)", "quotes per hour (log)", "bookmarks (log)", "-age at first sight, h (log)"])]:
    v = sum((-Z[:, ix[c[1:]]] if c.startswith("-") else Z[:, ix[c]]) for c in cols)
    print(f"  {label:40} AUC {roc_auc_score(y[te], v[te]):.3f} lift top10% {lift(v[te]):.2f}")
sc = StandardScaler().fit(X[tr]); model = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr])
p = model.predict_proba(sc.transform(X[te]))[:, 1]
print(f"{'logistic fit on the first 70%':32} {roc_auc_score(y[te], p):.3f} {lift(p):.2f}")
print("\nfit (standardised coefficients; raw coefficient = this / scale):")
for n, c, s, mu in sorted(zip(names, model.coef_[0], sc.scale_, sc.mean_), key=lambda t: -abs(t[1])):
    print(f"  {n:32} {c:+.3f}   scale {s:.3f} mean {mu:.3f}")
print(f"  intercept {model.intercept_[0]:+.3f}")
print("\nHelpful rate by requests (log2) band, whole period:")
d = X[:, 0]
for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 99)]:
    sel = (d >= lo) & (d < hi)
    if sel.sum(): print(f"  {lo}-{hi}: {sel.sum()} posts, {100 * y[sel].mean():.1f}%")
print("Helpful rate by age at first sight:")
age = np.array([float(r.get("age_h") or 0) for r in posts])
for lo, hi in [(0, 4), (4, 8), (8, 12), (12, 24), (24, 48), (48, 1e9)]:
    sel = (age >= lo) & (age < hi)
    if sel.sum(): print(f"  {lo}-{hi if hi < 1e8 else '+'}h: {sel.sum()} posts, {100 * y[sel].mean():.1f}%")

print("Helpful rate by note requests at first sight (count), posts under 8h old at first sight:")
young = np.array([float(r.get("age_h") or 0) < 8 for r in posts]); req = np.array([2 ** float(r.get("demand") or 0) - 1 for r in posts])
for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 8), (8, 1e9)]:
    sel = young & (req >= lo - 1e-6) & (req < hi - 1e-6)
    if sel.sum(): print(f"  {lo}-{hi - 1 if hi < 1e8 else '+'}: {sel.sum()} posts, {100 * y[sel].mean():.1f}%")
print("Helpful rate by requests gained within 2h of first sight (all ages):")
g = np.array([gain(r) for r in posts])
for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 1e9)]:
    sel = (g >= lo) & (g < hi)
    if sel.sum(): print(f"  +{lo}{'' if hi > 1e8 else '-' + str(hi - 1)}: {sel.sum()} posts, {100 * y[sel].mean():.1f}%")

# Request speed and its change, for posts under 8h old at first sight: requests per hour of the post's age when it
# reached the feed, requests added in the first and the second hour in the feed, and whether the second hour added more.
def window(r, lo_s, hi_s):
    """Requests added between lo_s and hi_s seconds after first sight; None if no observation falls in or after it."""
    o = sorted(obs.get(r["post_id"], [])); t0 = datetime.fromisoformat(o[0][0])
    at = lambda s: next((2 ** d - 1 for ts, d, _ in reversed(o) if (datetime.fromisoformat(ts) - t0).total_seconds() <= s), None)
    last = (datetime.fromisoformat(o[-1][0]) - t0).total_seconds()
    return None if last < hi_s * 0.75 else max(at(hi_s) - at(lo_s), 0.0)
def table(title, groups):
    print(title)
    for name, sel in groups:
        if sel.sum(): print(f"  {name}: {sel.sum()} posts, {100 * y[sel].mean():.1f}%")
v0 = req / np.maximum(age, 0.5)
h1 = np.array([np.nan if (w := window(r, 0, 3600)) is None else w for r in posts])
h2 = np.array([np.nan if (w := window(r, 3600, 7200)) is None else w for r in posts])
m30 = np.array([np.nan if (w := window(r, 0, 1800)) is None else w for r in posts])
table("Helpful rate by requests per hour of age at first sight (under 8h):",
      [(f"{lo:g}-{hi:g}/h" if hi < 1e8 else f"{lo:g}+/h", young & (v0 >= lo) & (v0 < hi)) for lo, hi in [(0, 1e-9), (1e-9, 0.25), (0.25, 0.5), (0.5, 1), (1, 1e9)]])
two = young & (req >= 2 - 1e-6); one = young & (req >= 1 - 1e-6) & ~two; fast = v0 >= 0.5
table("requests at first sight x speed at first sight (under 8h):",
      [("2+ requests, 0.5+/h", two & fast), ("2+ requests, slower", two & ~fast), ("1 request, 0.5+/h", one & fast), ("1 request, slower", one & ~fast)])
seen1 = young & ~np.isnan(h1)
table("requests at first sight x requests added in the first hour in the feed (under 8h, observed for an hour):",
      [("2+ and added", seen1 & two & (h1 > 0)), ("2+ and none added", seen1 & two & (h1 == 0)),
       ("1 and added", seen1 & one & (h1 > 0)), ("1 and none added", seen1 & one & (h1 == 0)),
       ("0 and added", seen1 & (req < 1 - 1e-6) & (h1 > 0)), ("0 and none added", seen1 & (req < 1 - 1e-6) & (h1 == 0))])
seen30 = young & ~np.isnan(m30)
table("requests added in the first 30 minutes in the feed (under 8h):",
      [("added", seen30 & (m30 > 0)), ("none", seen30 & (m30 == 0))])
seen2 = young & ~np.isnan(h1) & ~np.isnan(h2)
table("change of request speed: second hour in the feed against the first (under 8h, observed for two hours):",
      [("second hour added more", seen2 & (h2 > h1)), ("same, both adding", seen2 & (h2 == h1) & (h1 > 0)),
       ("second hour added fewer", seen2 & (h2 < h1)), ("none in either hour", seen2 & (h1 == 0) & (h2 == 0))])
total2 = req + np.nan_to_num(h1)
table("requests one hour after first sight (under 8h, observed for an hour):",
      [(f"{lo}-{hi - 1}" if hi < 1e8 else f"{lo}+", seen1 & (total2 >= lo - 1e-6) & (total2 < hi - 1e-6)) for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 5), (5, 1e9)]])


# A probability for every look at a post, and what picking by it would have chosen.
# One row per observation of a post (under 8h old at first sight, up to 3h in the feed, 10+ minutes apart): requests
# now, requests gained since first sight, time in the feed, age, projected views, quotes per hour. Each day's rows are
# predicted by a logistic fit on the other days, so every probability below is out of sample.
SNAP = ["requests now (log2)", "gained since first sight (log2)", "hours in feed (log1p)", "age, h (log10)", "projected 24h views (log)", "quotes per hour (log)"]
def snap_x(s, s0):
    t, d, a, imp, quo = s
    g = max((2 ** d - 1) - (2 ** s0[1] - 1), 0.0)
    return [d, math.log2(1 + g), math.log1p((t - s0[0]) / 3600), lg(a),
            lg(imp * (1 - 2 ** (-24 / 8)) / (1 - 2 ** (-max(a, 0.5) / 8))), lg(quo / max(a, 0.5))]
lab = {r["post_id"]: int(v) for r, v in zip(posts, y)}
R = []  # post, day, t, feed_h, age, requests now, gain, x
for pid, ss in snaps.items():
    if pid not in lab: continue
    ss = sorted(ss); last = -1e18
    for s in ss:
        if s[2] >= 8 or s[0] - ss[0][0] > 3 * 3600: break
        if s[0] - last < 600: continue
        last = s[0]; x = snap_x(s, ss[0])
        R.append((pid, first[pid]["ts"][:10], s[0], (s[0] - ss[0][0]) / 3600, s[2], 2 ** s[1] - 1, max((2 ** s[1] - 1) - (2 ** ss[0][1] - 1), 0.0), x))
SX = np.array([r[7] for r in R]); SY = np.array([lab[r[0]] for r in R]); days = np.array([r[1] for r in R])
per_post = Counter(r[0] for r in R); SW = np.array([1 / per_post[r[0]] for r in R])
print(f"\nprobability per observation: {len(per_post)} posts, {len(R)} observations, {sum(lab[p_] for p_ in per_post)} posts with a Helpful note, days {sorted(set(days))}")
oof = np.zeros(len(R))
for d_ in sorted(set(days)):
    tr_, te_ = days != d_, days == d_
    if SY[tr_].sum() < 10: continue
    sc_ = StandardScaler().fit(SX[tr_]); oof[te_] = LogisticRegression(max_iter=2000).fit(sc_.transform(SX[tr_]), SY[tr_], sample_weight=SW[tr_]).predict_proba(sc_.transform(SX[te_]))[:, 1]
feed = np.array([r[3] for r in R])
def wilson(k_, n_):
    if not n_: return (0, 0)
    ph = k_ / n_; z_ = 1.96; den = 1 + z_ * z_ / n_; mid = (ph + z_ * z_ / 2 / n_) / den; half = z_ * math.sqrt(ph * (1 - ph) / n_ + z_ * z_ / 4 / n_ / n_) / den
    return (100 * (mid - half), 100 * (mid + half))
print("out-of-sample AUC of the probability, by time in the feed at the observation:")
for lo, hi in [(0, 0.01), (0.01, 0.5), (0.5, 1), (1, 2), (2, 3)]:
    sel = (feed >= lo) & (feed < hi)
    if sel.sum() and 0 < SY[sel].sum() < sel.sum():
        print(f"  {lo:g}-{hi:g}h: {sel.sum()} observations, AUC {roc_auc_score(SY[sel], oof[sel]):.3f}; requests-now alone {roc_auc_score(SY[sel], SX[sel, 0]):.3f}")
print("calibration, last observation of each post within its first hour in the feed (predicted vs share with a Helpful note):")
last1 = {}
for i, r in enumerate(R):
    if r[3] <= 1: last1[r[0]] = i
idx = np.array(sorted(last1.values())); order = idx[np.argsort(oof[idx])]
for part in np.array_split(order, 5):
    k_ = int(SY[part].sum()); lo_, hi_ = wilson(k_, len(part))
    print(f"  predicted {100 * oof[part].mean():.1f}% ({100 * oof[part].min():.1f}-{100 * oof[part].max():.1f}): {len(part)} posts, {100 * k_ / len(part):.1f}% (95% {lo_:.0f}-{hi_:.0f})")

# Replay: every 5 minutes each rule sees the latest observation of every post still in the feed and picks posts to
# research. Rules are compared on the share of picked posts that got a Helpful note, at the same number of picks.
arrival = lambda h: next((w for lim, w in [(0.25, 1.0), (1.0, 0.75), (3.0, 0.46), (12.0, 0.30)] if h < lim), 0.19)
fresh = lambda a: next((w for lim, w in [(1, 0.80), (2, 0.95), (8, 1.00), (12, 0.83), (24, 0.67)] if a < lim), 0.59)
cur_score = lambda r: fresh(r[4]) * arrival(r[3]) * math.exp(0.5 * ((r[7][0] - 1.563) / 1.358 + (r[7][5] - 0.548) / 0.468 + (r[7][4] - 5.645) / 0.640))
by_post = defaultdict(list)
for i, r in enumerate(R): by_post[r[0]].append(i)
t_lo, t_hi = min(r[2] for r in R), max(r[2] for r in R)
def replay(rule, budget_24h=None):
    """rule(tick_rows, state) -> indices of R to pick now, best first. Returns picked observation indices."""
    picked, when, ptr, state = {}, [], {p_: 0 for p_ in by_post}, {"fills": []}
    t = t_lo
    while t <= t_hi + 300:
        rows_ = []
        for p_, ii in by_post.items():
            if p_ in picked: continue
            while ptr[p_] + 1 < len(ii) and R[ii[ptr[p_] + 1]][2] <= t: ptr[p_] += 1
            i = ii[ptr[p_]]
            if R[i][2] <= t and t - R[i][2] < 900: rows_.append(i)
        for i in rule(rows_, state, t)[:5]:
            if budget_24h and sum(1 for w in when if t - w < 86400) >= budget_24h: break
            picked[R[i][0]] = i; when.append(t)
        t += 300
    return list(picked.values())
def tiers(rows_, state, t):
    first_t = [i for i in rows_ if (R[i][6] >= 1 and R[i][3] <= 2) or R[i][5] >= 4 - 1e-6]
    state["fills"] = [w for w in state["fills"] if t - w < 6 * 3600]
    room = max(0, 4 - len(state["fills"]))  # two notes per six hours is about four researched posts
    fill = sorted((i for i in rows_ if i not in first_t and R[i][5] >= 1 - 1e-6), key=lambda i: -cur_score(R[i]))[:room]
    state["fills"] += [t] * len(fill)
    return sorted(first_t, key=lambda i: -cur_score(R[i])) + fill
def variant(min_req=1.0, fill_room=4, growth=True, views_min=0.0, key=None):
    """The rules in use with one part changed: request minimum, fill share, growth tier, projected-view floor, order."""
    key = key or (lambda i: cur_score(R[i]))
    def rule(rows_, state, t):
        rows_ = [i for i in rows_ if R[i][5] >= min_req - 1e-6 and R[i][7][4] >= views_min]
        first_t = [i for i in rows_ if growth and ((R[i][6] >= 1 and R[i][3] <= 2) or R[i][5] >= 4 - 1e-6)]
        state["fills"] = [w for w in state["fills"] if t - w < 6 * 3600]
        fill = sorted((i for i in rows_ if i not in first_t), key=lambda i: -key(i))[:max(0, fill_room - len(state["fills"]))]
        state["fills"] += [t] * len(fill)
        return sorted(first_t, key=lambda i: -key(i)) + fill
    return rule
def by_value(tau):
    return lambda rows_, state, t: sorted((i for i in rows_ if oof[i] * arrival(R[i][3]) >= tau), key=lambda i: -oof[i] * arrival(R[i][3]))
def by_p(tau):
    return lambda rows_, state, t: sorted((i for i in rows_ if oof[i] >= tau), key=lambda i: -oof[i])
def report(name, picks):
    k_ = sum(lab[R[i][0]] for i in picks); n_ = len(picks); lo_, hi_ = wilson(k_, n_)
    w = sorted(60 * R[i][3] for i in picks) or [0]
    ev = sum(lab[R[i][0]] * arrival(R[i][3]) for i in picks) / max(n_, 1)
    print(f"  {name:46} {n_:>4} picks ({n_ / len(set(days)):.1f}/day), Helpful-noted {100 * k_ / max(n_, 1):.1f}% (95% {lo_:.0f}-{hi_:.0f}), "
          f"Not-Helpful-noted {100 * sum(R[i][0] in unhelpful for i in picks) / max(n_, 1):.1f}%, "
          f"minutes in feed at pick median {w[len(w) // 2]:.0f}, timing-weighted {100 * ev:.1f}%")
    return n_
print("replay over the same posts:")
n_t = report("rules in use (growing first, fill 2 per 6h)", replay(tiers))
V6, V63 = math.log10(1e6), math.log10(3e5)
def either(views, order="growth", fill_room=0):
    """Growing or 4+ requests, or at least one request and this many projected views; optionally some fill."""
    def rule(rows_, state, t):
        rows_ = [i for i in rows_ if R[i][5] >= 1 - 1e-6]
        g = {i for i in rows_ if (R[i][6] >= 1 and R[i][3] <= 2) or R[i][5] >= 4 - 1e-6}
        big = {i for i in rows_ if R[i][7][4] >= views}
        state["fills"] = [w for w in state["fills"] if t - w < 6 * 3600]
        fill = sorted((i for i in rows_ if i not in g | big), key=lambda i: -cur_score(R[i]))[:max(0, fill_room - len(state["fills"]))]
        state["fills"] += [t] * len(fill)
        return sorted(g | big, key=lambda i: (-(i in g) - (i in big), -cur_score(R[i]))) + fill
    return rule
span = sorted(set(days)); early = set(span[: len(span) // 2])
for name, rule, budget in [("rules in use", tiers, None), ("rules in use, 20 a day", tiers, 20), ("request minimum 2", variant(min_req=2), None),
                           ("growing or 4+ only", variant(fill_room=0), None), ("1+ request and 1M+ views only", variant(views_min=V6), None),
                           ("growing, 4+, or 1M+ views", either(V6), None), ("growing, 4+, or 1M+ views, 20 a day", either(V6), 20),
                           ("growing, 4+, or 600k+ views", either(math.log10(6e5)), None),
                           ("growing, 4+, or 1M+ views, plus 1 fill per 6h", either(V6, fill_room=1), None)]:
    picks = replay(rule, budget)
    report(name, picks)
    for lbl, part in (("first half", [i for i in picks if R[i][1] in early]), ("second half", [i for i in picks if R[i][1] not in early])):
        k_ = sum(lab[R[i][0]] for i in part); lo_, hi_ = wilson(k_, len(part))
        print(f"      {lbl}: {len(part)} picks, Helpful-noted {100 * k_ / max(len(part), 1):.1f}% (95% {lo_:.0f}-{hi_:.0f})")
if len(sys.argv) > 3 and sys.argv[3] == "quick":
    raise SystemExit(0)
report("request minimum 2", replay(variant(min_req=2)))
report("no fill (growing or 4+ only)", replay(variant(fill_room=0)))
report("projected views 300k+", replay(variant(views_min=V63)))
report("projected views 1M+", replay(variant(views_min=V6)))
report("projected views 300k+, no request minimum", replay(variant(min_req=0, views_min=V63)))
report("projected views 1M+, no request minimum", replay(variant(min_req=0, views_min=V6)))
report("request minimum 2, projected views 300k+", replay(variant(min_req=2, views_min=V63)))
print("requests x projected 24h views, last observation of each post within its first hour in the feed (share with a Helpful / Not Helpful note):")
for rl, rh in [(0, 1), (1, 2), (2, 4), (4, 1e9)]:
    cells = []
    for vl, vh in [(0, 1e5), (1e5, 3e5), (3e5, 1e6), (1e6, 1e12)]:
        ii = [i for i in idx if rl - 1e-6 <= R[i][5] < rh - 1e-6 and vl <= 10 ** R[i][7][4] < vh]
        cells.append(f"{100 * sum(lab[R[i][0]] for i in ii) / len(ii):.0f}%/{100 * sum(R[i][0] in unhelpful for i in ii) / len(ii):.0f}% of {len(ii)}" if ii else "-")
    print(f"  requests {rl}{'+' if rh > 1e8 else ''}: under 100k {cells[0]} | 100-300k {cells[1]} | 300k-1M {cells[2]} | 1M+ {cells[3]}")
def match(make, target):
    lo_, hi_ = 0.0, 1.0
    for _ in range(18):
        mid = (lo_ + hi_) / 2
        if len(replay(make(mid))) > target: lo_ = mid
        else: hi_ = mid
    return hi_
for target, label in [(n_t, "same picks as the rules in use"), (21 * len(set(days)), "21 picks a day")]:
    tv, tp = match(by_value, target), match(by_p, target)
    report(f"probability x timing weight >= {tv:.3f} ({label})", replay(by_value(tv)))
    report(f"probability >= {tp:.3f} ({label})", replay(by_p(tp)))
report("current score, best first, 21 a day", replay(lambda rows_, state, t: sorted((i for i in rows_ if R[i][5] >= 1 - 1e-6), key=lambda i: -cur_score(R[i]))[:1], budget_24h=21))
print("posts per day whose probability x timing weight ever reaches a level (what a threshold lets through):")
peak = defaultdict(float)
for i, r in enumerate(R): peak[r[0]] = max(peak[r[0]], oof[i] * arrival(r[3]))
for tau in [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]:
    hit = [p_ for p_, v in peak.items() if v >= tau]
    if hit: print(f"  >= {tau:.2f}: {len(hit) / len(set(days)):.1f} posts/day, {100 * sum(lab[p_] for p_ in hit) / len(hit):.1f}% Helpful-noted")
sc_all = StandardScaler().fit(SX); m_all = LogisticRegression(max_iter=2000).fit(sc_all.transform(SX), SY, sample_weight=SW)
print("fit on all days (logit = intercept + sum coef * (x - mean) / scale):")
for n_, c, sc__, mu in zip(SNAP, m_all.coef_[0], sc_all.scale_, sc_all.mean_):
    print(f"  {n_:34} coef {c:+.4f} mean {mu:.4f} scale {sc__:.4f}")
print(f"  intercept {m_all.intercept_[0]:+.4f}")
B = np.random.default_rng(0); ids = list(per_post); coefs = []
for _ in range(200):  # posts resampled with replacement, for the spread of each coefficient
    take = Counter(B.choice(len(ids), len(ids)).tolist())
    cnt = {ids[j]: c for j, c in take.items()}; w_ = np.array([cnt.get(r[0], 0) for r in R]) * SW
    coefs.append(LogisticRegression(max_iter=2000).fit(sc_all.transform(SX), SY, sample_weight=w_).coef_[0])
coefs = np.array(coefs)
print("coefficient spread over 200 resamples of posts (2.5%, 97.5%):")
for j, n_ in enumerate(SNAP):
    print(f"  {n_:34} {np.percentile(coefs[:, j], 2.5):+.3f} .. {np.percentile(coefs[:, j], 97.5):+.3f}")
