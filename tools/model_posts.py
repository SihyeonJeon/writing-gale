"""Which posts reward a note, modelled from several sides at the moment five minutes after a post reaches our feed.

Three outcomes, one table of signals, the live four-signal score as the base every other family has to beat:
  noted    somebody's note on the post is Helpful
  net      share of the post's notes that are Helpful minus the share that are Not Helpful (what a writer's limit is computed from)
  bad      somebody's note on the post is Not Helpful, among posts with a resolved note
Families: how fast it moves; what kind of engagement it draws, weighted as X's open ranking code weights it; X's rules for
new posts; who asked for a note; the author; the content; the hour; its place among posts in the feed at the same time.
Aggregates only.   python tools/model_posts.py data/ledger.jsonl
"""
import csv, io, json, math, sys, tempfile, time, urllib.request, warnings, zipfile
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

csv.field_size_limit(10**9); warnings.filterwarnings("ignore"); T_START = time.time()
BASE = "https://ton.twimg.com/birdwatch-public-data/{d:%Y/%m/%d}/{kind}/{kind}-{i:05d}.zip"
H, NH = "CURRENTLY_RATED_HELPFUL", "CURRENTLY_RATED_NOT_HELPFUL"
ts = lambda r: datetime.fromisoformat(r["ts"]).timestamp()
lg = lambda v: math.log10(1 + max(0.0, float(v or 0)))
WAIT = 5  # minutes in the feed when the choice is made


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


pool = ThreadPoolExecutor(2); F = {k: pool.submit(files, k) for k in ("notes", "noteStatusHistory")}
def rows(kind):
    for p in F[kind].result():
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                with z.open(n) as f: yield from csv.DictReader(io.TextIOWrapper(f, "utf-8", newline=""), delimiter="\t")


first, snaps = {}, defaultdict(list)
for line in open(sys.argv[1]):
    try: r = json.loads(line)
    except json.JSONDecodeError: continue
    if r.get("decision") in ("seen", "feed_observed"):
        if r["decision"] == "seen": first.setdefault(r["post_id"], r)
        if r["post_id"] in first: snaps[r["post_id"]].append(r)
notes = {}; last = 0
for r in rows("notes"):
    last = max(last, int(r["createdAtMillis"]) / 1000)
    if r["tweetId"] in first and r["classification"] == "MISINFORMED_OR_POTENTIALLY_MISLEADING": notes[r["noteId"]] = r["tweetId"]
res = defaultdict(list)
for r in rows("noteStatusHistory"):
    if r["noteId"] in notes: res[notes[r["noteId"]]].append(r["currentStatus"])

P = sorted((p for p, r in first.items() if float(r.get("age_h") or 99) < 8 and ts(r) < last - 3 * 86400), key=lambda p: ts(first[p]))
t0 = np.array([ts(first[p]) for p in P]); day = np.array([first[p]["ts"][:10] for p in P]); D = sorted(set(day))
noted = np.array([H in res[p] for p in P]); bad = np.array([NH in res[p] for p in P]); resolved = noted | bad
nH, nNH, nA = (np.array(v, float) for v in zip(*[(res[p].count(H), res[p].count(NH), len(res[p])) for p in P]))
print(f"{len(P)} posts under 8h at first sight, {len(D)} days {D[0]} to {D[-1]}; a Helpful note on {noted.sum()} ({noted.mean():.1%}), a Not Helpful note on {bad.sum()} ({bad.mean():.1%}), both on {(noted & bad).sum()}; notes {int(nA.sum())}: Helpful {int(nH.sum())}, Not Helpful {int(nNH.sum())}")

req = lambda r: 2 ** float(r.get("demand") or 0) - 1
hist = defaultdict(list)
for p in sorted(first, key=lambda p: ts(first[p])): hist[first[p].get("author_id")].append(p)
topic_n = Counter(t for p in P for t in first[p].get("topics") or []); TOP = [t for t, n in topic_n.most_common(25) if n >= 25]


def row(p):
    a = first[p]; s = [r for r in snaps[p] if ts(r) - ts(a) <= WAIT * 60 + 30] or [a]; b = s[-1]
    m0, m1 = a.get("post_public_metrics") or {}, b.get("post_public_metrics") or {}
    dt = max((ts(b) - ts(a)) / 3600, 1e-9); age = max(float(a.get("age_h") or .5), .25); two = len(s) > 1
    g = lambda k: float(m1.get(k) or 0); now = lambda k: max(0.0, g(k) - float(m0.get(k) or 0)) / dt if two else float(m0.get(k) or 0) / age
    views = max(g("impression_count"), 1); per = lambda k, prior: math.log10((g(k) + prior * 500) / (views + 500))  # shrunk toward a usual rate
    au = a.get("author_public_metrics") or {}; fol = float(au.get("followers_count") or 0)
    like, rep, rt, qt, bm = (g(k + "_count") for k in ("like", "reply", "retweet", "quote", "bookmark"))
    x_all = (.708 * like + 5 * rep + rt + 7 * qt); x_now = .708 * now("like_count") + 5 * now("reply_count") + now("retweet_count") + 7 * now("quote_count")
    vh = now("impression_count"); hour = datetime.fromisoformat(a["ts"]).hour; wd = datetime.fromisoformat(a["ts"]).weekday()
    old = [o for o in hist[a.get("author_id")] if ts(first[o]) < ts(a) - 3 * 86400]
    tp = set(a.get("topics") or [])
    return {
        "live": [math.log2(1 + req(b)), lg(vh), lg(vh) - lg(float(m0.get("impression_count") or 0) / age), lg(now("reply_count"))],
        "engagement mix": {"X-weighted per view": math.log10((x_all + 5) / (views + 500)), "X-weighted per view, last minutes": math.log10((x_now + 5) / (vh + 500)), "X-weighted per h, last minutes": lg(x_now),
                "likes per view": per("like_count", .01), "replies per view": per("reply_count", .001), "reposts per view": per("retweet_count", .002), "quotes per view": per("quote_count", .0002), "bookmarks per view": per("bookmark_count", .001),
                "replies to likes": math.log10((rep + 1) / (like + 5)), "quotes to reposts": math.log10((qt + 1) / (rt + 5)), "replies to likes, last minutes": math.log10((now("reply_count") + 3) / (now("like_count") + 15)), "quotes speeding up": lg(now("quote_count")) - lg(float(m0.get("quote_count") or 0) / age),
                "likes speeding up": lg(now("like_count")) - lg(float(m0.get("like_count") or 0) / age), "replies speeding up": lg(now("reply_count")) - lg(float(m0.get("reply_count") or 0) / age)},
        "X new-post rules": {"projected views, 8h half-life": float(b.get("views_24h") or 0), "under 2h and 50k followers": float(age < 2 and fol < 50000), "under 2h": float(age < 2), "over 32 likes": float(like >= 32), "views now": lg(views), "age": lg(age), "views per follower": lg(views) - lg(fol)},
        "requests": {"note requests": math.log2(1 + float(b.get("request_notes") or 0)), "links offered": math.log2(1 + float(b.get("request_links") or 0)), "requests gained": math.log2(1 + max(0, req(b) - req(a))), "requests per view": math.log10((req(b) + .1) / (views + 1000)), "requests per h of age": lg(req(b) / age)},
        "author": {"followers": lg(fol), "following": lg(au.get("following_count")), "posts written": lg(au.get("tweet_count")), "listed": lg(au.get("listed_count")), "listed per follower": lg(au.get("listed_count")) - lg(fol), "in our feed before": math.log2(1 + len(old)), "Helpful-noted before": float(any(H in res[o] for o in old)), "Not-Helpful-noted before": float(any(NH in res[o] for o in old))},
        "content": {"media": float(float(a.get("media") or 1) > 1), "media with an existing note": float(bool(a.get("media_note"))), "has a link": float(any("/status/" not in (u or "") for u in a.get("urls") or [])), "topics given": float(len(tp)), "topic weight": float(a.get("topic") or 1), "checkable": float(a.get("checkable") or 1), **{f"lang {l}": float(a.get("lang") == l) for l in ("en", "ja", "es", "pt")}, **{f"topic: {t}": float(t in tp) for t in TOP}},
        "hour": {"sin": math.sin(hour / 24 * 2 * math.pi), "cos": math.cos(hour / 24 * 2 * math.pi), "weekend": float(wd >= 5)},
    }


R = [row(p) for p in P]; base = np.array([r["live"] for r in R], float)
FAM = {k: (list(R[0][k]), np.array([list(r[k].values()) for r in R], float)) for k in R[0] if k != "live"}
# Place among the posts first seen in the 24 hours before, as a search result's rank only means something against its own list.
C = np.column_stack([base, FAM["engagement mix"][1][:, 1], FAM["engagement mix"][1][:, 8]]); rel = np.full(C.shape, .5)
for i in range(len(P)):
    j = bisect_left(t0, t0[i] - 86400); w = C[j:i][t0[j:i] < t0[i] - WAIT * 60]
    if len(w) >= 20: rel[i] = ((w < C[i]).mean(0) + (w <= C[i]).mean(0)) / 2
FAM["place in the feed"] = (["requests", "views per h", "views speed-up", "replies per h", "X-weighted per view", "replies to likes"], rel)

logit = lambda c=.05: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500))
trees = lambda: HistGradientBoostingClassifier(max_iter=60, learning_rate=.05, max_leaf_nodes=6, min_samples_leaf=30, l2_regularization=5, random_state=0)
near = lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(64))
half = D[len(D) // 2:]
def oof(make, X, y, ok, forward=False):
    out = np.full(len(y), np.nan)
    for d in (half if forward else D):
        tr = ok & ((day < d) if forward else (day != d)); te = ok & (day == d)
        if te.any() and y[tr].sum() >= 8: out[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out
auc = lambda y, s: roc_auc_score(y[~np.isnan(s)], s[~np.isnan(s)]) if len(set(y[~np.isnan(s)])) > 1 else float("nan")
rng = np.random.default_rng(0); DRAWS = [rng.choice(D, len(D)) for _ in range(400)]; IDX = {d: np.where(day == d)[0] for d in D}
def against(y, s, b, level):
    """Difference in AUC against the base, whole days resampled; the lower bound allows for the number of families tried."""
    v = []
    for dr in DRAWS:
        i = np.concatenate([IDX[d] for d in dr]); i = i[~np.isnan(s[i]) & ~np.isnan(b[i])]
        if len(set(y[i])) > 1: v.append(roc_auc_score(y[i], s[i]) - roc_auc_score(y[i], b[i]))
    return np.mean(v), np.percentile(v, 100 * level), np.percentile(v, 97.5)
def net(s, k):
    """Net Helpful share of the notes on the k best posts a day."""
    ok = ~np.isnan(s); pick = np.concatenate([(i := IDX[d][ok[IDX[d]]])[np.argsort(-s[i])[:k]] for d in D if ok[IDX[d]].any()])
    return (nH[pick].sum() - nNH[pick].sum()) / max(nA[pick].sum(), 1), noted[pick].mean(), bad[pick].mean()

everyone = np.ones(len(P), bool)
for title, y, ok in (("a Helpful note on the post", noted, everyone), ("a Not Helpful note, among posts with a resolved note", bad, resolved)):
    print(f"\n== {title}: {y[ok].sum()} of {ok.sum()}")
    b = oof(logit, base, y, ok); bf = oof(logit, base, y, ok, True); lv = .05 / len(FAM)
    print(f"  live four signals: AUC {auc(y, b):.3f}, trained on earlier days {auc(y, bf):.3f}")
    keep = []
    for k, (names, X) in FAM.items():
        s, sf, alone = oof(logit, np.hstack([base, X]), y, ok), oof(logit, np.hstack([base, X]), y, ok, True), oof(logit, X, y, ok)
        m, lo, hi = against(y, s, b, lv); mf = auc(y, sf) - auc(y, bf); keep += [k] if m > 0 and mf > 0 else []
        print(f"  {k}: alone {auc(y, alone):.3f}; added {m:+.3f} (corrected {lo:+.3f} to {hi:+.3f}); earlier days only {mf:+.3f}{'  PASSES' if lo > 0 and mf > 0 else ''}")
        best = sorted(((auc(y, np.where(ok, X[:, i], np.nan)), n) for i, n in enumerate(names)), key=lambda t: -abs(t[0] - .5))[:5]
        print("      strongest single signals:", ", ".join(f"{n} {a:.2f}" for a, n in best))
    full = np.hstack([base] + [X for _, X in FAM.values()]); some = np.hstack([base] + [FAM[k][1] for k in keep]) if keep else base
    print("  families that helped both ways:", keep)
    for name, mk, X in (("all signals, logistic", lambda: logit(.01), full), ("all signals, trees", trees, full), ("all signals, 64 nearest", near, full), ("helpful families, logistic", lambda: logit(.02), some), ("helpful families, trees", trees, some), ("live signals, trees", trees, base)):
        s, sf = oof(mk, X, y, ok), oof(mk, X, y, ok, True); m, lo, hi = against(y, s, b, .025)
        print(f"  {name}: AUC {auc(y, s):.3f} ({m:+.3f}, {lo:+.3f} to {hi:+.3f}); earlier days only {auc(y, sf):.3f}" + (f"; best 10 a day: Helpful-noted {net(s, 10)[1]:.1%}, Not-Helpful-noted {net(s, 10)[2]:.1%}, net share of notes {net(s, 10)[0]:+.1%}" if ok.all() else ""))
    if ok.all(): print(f"  live four signals, best 10 a day: Helpful-noted {net(b, 10)[1]:.1%}, Not-Helpful-noted {net(b, 10)[2]:.1%}, net share of notes {net(b, 10)[0]:+.1%}; every post: net {(nH.sum() - nNH.sum()) / nA.sum():+.1%}")

print("\n== both at once: chance of a Helpful note minus a multiple of the chance of a Not Helpful one")
h, n = oof(logit, base, noted, everyone), None
nx = np.hstack([base] + [FAM[k][1] for k in ("engagement mix", "content", "author")]); n = oof(lambda: logit(.02), nx, bad, everyone)
print(f"  a Not Helpful note told over all posts: AUC {auc(bad, n):.3f}")
for w in (0, .5, 1, 2):
    v = net(h - w * n, 10); print(f"  weight {w}: best 10 a day Helpful-noted {v[1]:.1%}, Not-Helpful-noted {v[2]:.1%}, net share of notes {v[0]:+.1%}")
print(f"done in {time.time() - T_START:.0f}s")
