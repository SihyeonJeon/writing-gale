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
    for back in range(6):
        d = datetime.now(timezone.utc) - timedelta(days=back)
        try:
            path = tempfile.mktemp(suffix=".zip")
            urllib.request.urlretrieve(BASE.format(d=d, kind=kind), path)
            return path, d.date()
        except Exception:
            continue
    raise SystemExit(f"no {kind} file in the last 6 days")


def rows(path):
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            with z.open(name) as f:
                yield from csv.DictReader(io.TextIOWrapper(f, "utf-8", newline=""), delimiter="\t")


first = {}
for line in open(sys.argv[1]):
    try:
        r = json.loads(line)
    except json.JSONDecodeError:
        continue
    if r.get("decision") == "seen" and r.get("post_id") not in first:
        first[r["post_id"]] = r
print(f"posts first seen in our feed: {len(first)}, from {min(r['ts'] for r in first.values())[:10]} to {max(r['ts'] for r in first.values())[:10]}")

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
    }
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
