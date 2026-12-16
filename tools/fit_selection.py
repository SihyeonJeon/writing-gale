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


first, obs = {}, {}
for line in open(sys.argv[1]):
    try:
        r = json.loads(line)
    except json.JSONDecodeError:
        continue
    if r.get("decision") == "seen" and r.get("post_id") not in first:
        first[r["post_id"]] = r
    if r.get("decision") in ("seen", "feed_observed") and r.get("post_id"):
        obs.setdefault(r["post_id"], []).append((r["ts"], float(r.get("demand") or 0), float(r.get("age_h") or 0)))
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
helpful = set()
for r in rows(fetch("noteStatusHistory")[0]):
    if r["noteId"] in note_post and r["currentStatus"] == "CURRENTLY_RATED_HELPFUL":
        helpful.add(note_post[r["noteId"]])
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
