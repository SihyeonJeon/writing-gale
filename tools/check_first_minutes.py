"""Can the first minutes of a post in our feed tell which posts will carry a Helpful note, and where do our own minutes go?

Aggregates only.   uv run --with scikit-learn --with numpy tools/check_first_minutes.py data/ledger.jsonl <writer id to profile>
"""
import csv, io, json, math, sys, tempfile, warnings, urllib.request, zipfile
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

csv.field_size_limit(10**9); warnings.filterwarnings("ignore")
who = sys.argv[2]
BASE = "https://ton.twimg.com/birdwatch-public-data/{d:%Y/%m/%d}/{kind}/{kind}-{i:05d}.zip"
ts = lambda r: datetime.fromisoformat(r["ts"]).timestamp()
lg = lambda v: math.log10(1 + max(0.0, float(v or 0)))
made = lambda p: ((int(p) >> 22) + 1288834974657) / 1000


def files(kind):
    for back in range(6):
        d, out = datetime.now(timezone.utc) - timedelta(days=back), []
        while True:
            path = tempfile.mktemp(suffix=".zip")
            try:
                urllib.request.urlretrieve(BASE.format(d=d, kind=kind, i=len(out)), path)
            except Exception:
                break
            out.append(path)
        if out:
            return out
    raise SystemExit("no " + kind)


pool = ThreadPoolExecutor(3); F = {k: pool.submit(files, k) for k in ("notes", "noteStatusHistory", "batSignals")}
def rows(kind):
    for p in F[kind].result():
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                with z.open(n) as f:
                    yield from csv.DictReader(io.TextIOWrapper(f, "utf-8", newline=""), delimiter="\t")


first, snaps, done, passes = {}, defaultdict(list), [], []
for line in open(sys.argv[1]):
    try:
        r = json.loads(line)
    except json.JSONDecodeError:
        continue
    d = r.get("decision")
    if d in ("seen", "feed_observed"):
        if d == "seen": first.setdefault(r["post_id"], r)
        if r["post_id"] in first and ts(r) - ts(first[r["post_id"]]) < 7500: snaps[r["post_id"]].append(r)
        passes.append(ts(r))
    elif d == "research_completed" and r.get("test_mode") is False:
        done.append(r)

notes = [r for r in rows("notes") if r["tweetId"] in first or r["noteAuthorParticipantId"] == who]
nid = {r["noteId"]: r for r in notes}
helpful, theirs = set(), []
for r in rows("noteStatusHistory"):
    if r["noteId"] in nid:
        n = nid[r["noteId"]]
        if r["currentStatus"] == "CURRENTLY_RATED_HELPFUL": helpful.add(n["tweetId"])
        if n["noteAuthorParticipantId"] == who: theirs.append((int(n["createdAtMillis"]) / 1000, n["tweetId"], r["currentStatus"]))
last = max(int(r["createdAtMillis"]) for r in notes) / 1000
xl = {r["tweetId"]: float(r.get("apiXlFeedEligibleAtMillis") or -1) / 1000 for r in rows("batSignals") if r["tweetId"] in {p for _, p, _ in theirs}}

q = lambda v: "n=0" if not v else f"n={len(v)} p10 {np.percentile(v, 10):.1f} p25 {np.percentile(v, 25):.1f} median {np.median(v):.1f} p75 {np.percentile(v, 75):.1f} p90 {np.percentile(v, 90):.1f}"
print("== the profiled writer")
theirs.sort(); gap = [(t - xl[p]) / 60 for t, p, _ in theirs if xl.get(p, -1) > 0]
print("minutes from feed entry to note:", q(gap), "| within 1/2/3/5/10 min:", [sum(0 <= g <= m for g in gap) for m in (1, 2, 3, 5, 10)], "before entry:", sum(g < 0 for g in gap))
print("Helpful at:", sorted(round((t - xl[p]) / 60, 1) for t, p, s in theirs if s == "CURRENTLY_RATED_HELPFUL" and xl.get(p, -1) > 0))
print("minutes between its notes in a row:", q([(b[0] - a[0]) / 60 for a, b in zip(theirs, theirs[1:])]))
print("notes by UTC hour:", dict(sorted(Counter(datetime.fromtimestamp(t, timezone.utc).hour for t, *_ in theirs).items())))
print("second of the minute, by tenths:", [sum(int(t % 60 // 10) == k for t, *_ in theirs) for k in range(6)])
print("post age at note, h:", q([(t - made(p)) / 3600 for t, p, _ in theirs]))
mine = [first[p] for _, p, _ in theirs if p in first]
print("its posts in our feed, at first sight: requests", [round(2 ** float(r.get("demand") or 0) - 1) for r in mine], "projected views (log10)", [round(float(r.get("views_24h") or 0), 1) for r in mine],
      "followers (log10)", [round(lg((r.get("author_public_metrics") or {}).get("followers_count")), 1) for r in mine], "media", sum(float(r.get("media") or 1) > 1 for r in mine))

print("\n== our minutes: pass start to research done, first one or two of a pass")
passes = sorted(set(passes)); by = defaultdict(list); prev = 0
for r in sorted(done, key=ts):
    t = ts(r); i = bisect_right(passes, t) - 1; s = passes[i] if i >= 0 else 0
    if s > prev and t - s < 1800:
        tr = r["validation_trace"]; inp = next((x for x in tr if x["stage"] == "input"), {})
        kind = "video" if inp.get("video_status") else "photo" if inp.get("images") else "text"
        by[kind].append((t - s) / 60); by[f"{kind}, {'with' if max([x.get('round', 0) for x in tr]) else 'no'} repair"].append((t - s) / 60)
    prev = t
for k in sorted(by): print(f"  {k}: {q(by[k])} min")

print("\n== which posts carry a Helpful note, told from the first minutes in our feed (posts under 8h at first sight)")
P = [p for p, r in first.items() if float(r.get("age_h") or 99) < 8 and ts(r) < last - 3 * 86400]
y = np.array([p in helpful for p in P]); day = np.array([first[p]["ts"][:10] for p in P])
print(f"{len(P)} posts, {y.sum()} with a Helpful note ({y.mean():.1%}), {len(set(day))} days")
NAMES = ["requests", "requests gained", "projected views", "views per h now", "views speed-up", "quotes per h now", "replies per h now", "likes per h now", "followers", "views per follower", "age", "media", "lang ja", "lang en"]
def x_at(p, T):
    s0 = first[p]; s = [r for r in snaps[p] if ts(r) - ts(s0) <= T * 60 + 30] or [s0]; b = s[-1]; m0, m1 = s0.get("post_public_metrics") or {}, b.get("post_public_metrics") or {}
    dt = max((ts(b) - ts(s0)) / 3600, 1e-9); age0 = max(float(s0.get("age_h") or .5), .25); req = lambda r: 2 ** float(r.get("demand") or 0) - 1
    now = lambda k: max(0, (m1.get(k) or 0) - (m0.get(k) or 0)) / dt if len(s) > 1 else (m0.get(k) or 0) / age0
    base = (m0.get("impression_count") or 0) / age0; fol = (s0.get("author_public_metrics") or {}).get("followers_count") or 0
    return [math.log2(1 + req(b)), math.log2(1 + max(0, req(b) - req(s0))), float(b.get("views_24h") or 0), lg(now("impression_count")), lg(now("impression_count")) - lg(base), lg(now("quote_count")), lg(now("reply_count")),
            lg(now("like_count")), lg(fol), lg(m1.get("impression_count")) - lg(fol), lg(b.get("age_h")), float(s0.get("media") or 1) > 1, s0.get("lang") == "ja", s0.get("lang") == "en"]
RATE = ((15, .078), (30, .060), (60, .065), (120, .052), (240, .036))  # Helpful share of the first 50 notes of writers under the same limit, by minutes from feed entry
rng = np.random.default_rng(0)
for T in (0, 5, 10, 15, 30, 60, 120):
    X = np.array([x_at(p, T) for p in P], float); oof = np.zeros(len(P))
    for d in sorted(set(day)):
        tr = day != d; oof[~tr] = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=2000)).fit(X[tr], y[tr]).predict_proba(X[~tr])[:, 1]
    def top(s, k):
        pick = np.concatenate([np.where(day == d)[0][np.argsort(-s[day == d])[:k]] for d in sorted(set(day))]); return y[pick].mean(), len(pick)
    bs = [roc_auc_score(y[i], oof[i]) for i in (rng.integers(0, len(P), len(P)) for _ in range(200)) if y[i].any()]
    a, n = top(oof, 10); b, _ = top(oof, 20); c, _ = top(X[:, 0] + .01 * X[:, 2], 10)
    print(f"  after {T:>3} min: all signals AUC {roc_auc_score(y, oof):.3f} (95% {np.percentile(bs, 2.5):.3f}-{np.percentile(bs, 97.5):.3f}); best 10 a day {a:.1%}, best 20 {b:.1%} (n={n}); requests alone, best 10 {c:.1%}")
    if T in (0, 10, 30): print("      each signal alone:", ", ".join(f"{k} {roc_auc_score(y, X[:, i]):.2f}" for i, k in enumerate(NAMES)))
print("speed: Helpful share of comparable writers by minutes from entry:", RATE)

print("\n== is it real? (5 and 10 minutes)")
second = lambda p, T: any(60 < ts(r) - ts(first[p]) <= T * 60 + 30 for r in snaps[p])
fit = lambda X, y: make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=2000)).fit(X, y)
order = sorted(set(day))
for T in (5, 10):
    has = np.array([second(p, T) for p in P])
    print(f"  {T} min: a second snapshot exists for {has.sum()} of {len(P)} posts; Helpful-noted {y[has].mean():.1%} with, {y[~has].mean():.1%} without; per day " + str({d[5:]: f"{has[day == d].sum()}/{(day == d).sum()}" for d in order}))
    X = np.array([x_at(p, T) for p in P], float); X0 = np.array([x_at(p, 0) for p in P], float)
    for name, Z in (("first sight only", X0), ("first minutes", X)):
        oof = np.full(len(P), np.nan)
        for d in order:
            tr = has & (day != d); te = has & (day == d)
            if te.any(): oof[te] = fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
        fwd = np.full(len(P), np.nan); days_ = [d for d in order if (has & (day == d)).any()]
        for d in days_[len(days_) // 2:]:
            tr = has & (day < d); te = has & (day == d)
            if y[tr].sum() >= 10: fwd[te] = fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
        a, b = ~np.isnan(oof), ~np.isnan(fwd)
        k = lambda v, m: y[m][np.argsort(-v[m])[: max(1, int(.1 * m.sum()))]].mean()
        print(f"    only posts with a second snapshot, {name}: AUC {roc_auc_score(y[a], oof[a]):.3f}, top tenth {k(oof, a):.1%} of base {y[a].mean():.1%} | trained on earlier days only: AUC {roc_auc_score(y[b], fwd[b]):.3f} (n={b.sum()}, {y[b].sum()} Helpful), top tenth {k(fwd, b):.1%}")
    print("    without a second snapshot: gaps to the next one, min:", q([(ts(r[1]) - ts(r[0])) / 60 for p in P if not second(p, T) and len(r := snaps[p]) > 1]), "; never seen again within 2h:", sum(len(snaps[p]) < 2 for p in P))

print("\n== replay in time order, 10 notes in any 24 hours, one in two picked posts becoming a note")
speed = lambda m: next((v for lim, v in RATE if m < lim), .009)
rate = lambda t: float(t)
def rule_now(p):
    """When the live rule picks the post: a request, and growth, four requests or a million projected views; seen under 120 min ago."""
    s0 = first[p]; r0 = 2 ** float(s0.get("demand") or 0) - 1
    for r in snaps[p]:
        n, w = 2 ** float(r.get("demand") or 0) - 1, ts(r) - ts(s0)
        if w <= 7200 and n >= 1 - 1e-6 and (n - r0 >= 1 - 1e-6 or n >= 4 - 1e-6 or 10 ** float(r.get("views_24h") or 0) >= 1e6): return ts(r)
def play(events, name):
    out = []
    for seed in range(40):
        g = np.random.default_rng(seed); used, got = [], []
        for t, p in sorted(events):
            used = [u for u in used if t - u < 86400]
            if len(used) >= 10 or g.random() > .5: continue
            used.append(t); got.append((p, (t - ts(first[p])) / 60 + 4))
        out.append((len(got), sum(p in helpful for p, _ in got), sum((p in helpful) * speed(m) / .078 for p, m in got), np.median([m for _, m in got]) if got else 0))
    o = np.mean(out, axis=0); n = len(order)
    print(f"  {name}: {len(events) / n:.0f} picked a day, notes {o[0] / n:.1f} a day, on Helpful-noted posts {o[1] / max(o[0], 1):.1%} = {o[1] / n:.2f} a day, weighted by speed {o[2] / n:.2f}, median {o[3]:.0f} min after first sight")
play([(t, p) for p in P if (t := rule_now(p))], "live rule (growth in requests)")
play([(ts(first[p]), p) for p in P if float(first[p].get("demand") or 0) >= 1 - 1e-6], "at first sight, a request")
for T in (5, 10):
    X = np.array([x_at(p, T) for p in P], float); oof = np.zeros(len(P))
    for d in order: tr = day != d; oof[~tr] = fit(X[tr], y[tr]).predict_proba(X[~tr])[:, 1]
    for per in (10, 15, 20, 30):
        cut = np.sort(oof)[::-1][min(len(P) - 1, per * len(order))]
        play([(ts(first[p]) + T * 60, p) for p, v in zip(P, oof) if v > cut], f"first {T} minutes, {per} a day over the line")
        if per == 20: play([(ts(first[p]) + T * 60, p) for p, v in zip(P, oof) if v > cut] + [(t, p) for p, v in zip(P, oof) if v <= cut and (t := rule_now(p))], f"first {T} minutes, 20 a day, then the live rule")
m = fit(X := np.array([x_at(p, 5) for p in P], float), y); sc, lr = m[0], m[1]
print("fit at 5 minutes (standardised):", {k: round(float(c), 2) for k, c in zip(NAMES, lr.coef_[0])})

print("\n== four signals, fitted on 5, 10 and 30 minutes together")
K = [NAMES.index(k) for k in ("requests", "views per h now", "views speed-up", "replies per h now")]
XT = {T: np.array([x_at(p, T) for p in P], float)[:, K] for T in (5, 10, 30)}
pooled = lambda m: fit(np.vstack([XT[T][m] for T in XT]), np.concatenate([y[m]] * len(XT)))
o4 = {T: np.zeros(len(P)) for T in XT}
for d in order:
    m = pooled(day != d)
    for T in XT: o4[T][day == d] = m.predict_proba(XT[T][day == d])[:, 1]
fw = np.full(len(P), np.nan)
for d in order[len(order) // 2:]: fw[day == d] = pooled(day < d).predict_proba(XT[5][day == d])[:, 1]
b = ~np.isnan(fw); print("  other days held out, AUC:", {T: round(roc_auc_score(y, o4[T]), 3) for T in XT}, f"| trained on earlier days only, 5 min: {roc_auc_score(y[b], fw[b]):.3f}")
final = pooled(np.ones(len(P), bool)); pf = final.predict_proba(XT[5])[:, 1]
for per in (15, 20, 25, 30):
    cut = np.sort(o4[5])[::-1][per * len(order)]; e = [(ts(first[p]) + 300, p) for p, v in zip(P, o4[5]) if v > cut]
    play(e + [(t, p) for p, v in zip(P, o4[5]) if v <= cut and (t := rule_now(p))], f"line for {per} a day ({np.sort(pf)[::-1][per * len(order)]:.4f}), then the live rule")
late = np.array([d >= order[len(order) // 2] for d in day]); cut = np.sort(o4[5])[::-1][20 * len(order)]
for nm, mk in (("first half", ~late), ("second half", late)):
    pick = mk & (o4[5] > cut); lr_ = np.array([rule_now(p) is not None for p in P]) & mk
    print(f"  {nm}: over the line {pick.sum()}, Helpful-noted {y[pick].mean():.1%}; live rule {lr_.sum()}, {y[lr_].mean():.1%}; both {(pick & lr_).sum()}")
print("  mean", final[0].mean_.round(4).tolist(), "scale", final[0].scale_.round(4).tolist(), "coef", final[1].coef_[0].round(4).tolist(), "intercept", round(float(final[1].intercept_[0]), 4))
asked = np.array([2 ** x[0] - 1 >= 1 - 1e-6 for x in XT[5]])
for per in (20, 25):
    cut = np.sort(o4[5])[::-1][per * len(order)]; over = o4[5] > cut
    print(f"  line for {per} a day: with a request at 5 min {(over & asked).sum()} posts, Helpful-noted {y[over & asked].mean():.1%}; without {(over & ~asked).sum()}, {y[over & ~asked].mean():.1%}")
    play([(ts(first[p]) + 300, p) for p, v in zip(P, over & asked) if v] + [(t, p) for p, v in zip(P, over & asked) if not v and (t := rule_now(p))], f"line for {per} a day, only with a request, then the live rule")

print("\n== do bursts of one subject and the author's record add to it?")
import re
t0 = {p: ts(first[p]) for p in first}
seq = sorted(first, key=t0.get); T_ = np.array([t0[p] for p in seq])
topics = {p: set(first[p].get("topics") or []) for p in first}
freq = Counter(t for p in first for t in topics[p]); rare = {p: {t for t in topics[p] if freq[t] <= .03 * len(first)} for p in first}
links = {p: {u for u in (first[p].get("urls") or []) + (first[p].get("suggested_urls") or []) if u and "/status/" not in u} for p in first}
who_ = {p: first[p].get("author_id") for p in first}
def before(p, hours):
    lo, hi = np.searchsorted(T_, t0[p] - hours * 3600), np.searchsorted(T_, t0[p] + 300)
    return [o for o in seq[lo:hi] if o != p]
def extra(p):
    d1, d14 = before(p, 24), before(p, 24 * 14)
    same = [o for o in d1 if rare[o] & rare[p]]; h6 = [o for o in same if t0[p] - t0[o] < 21600]
    old = [o for o in d14 if who_[o] == who_[p] and who_[p]]
    old_h = [o for o in old if o in helpful and t0[p] - t0[o] > 2 * 86400]  # a rating takes time to be public
    req = lambda o: 2 ** float(first[o].get("demand") or 0) - 1
    return [math.log2(1 + len(same)), math.log2(1 + len(h6)), math.log2(1 + sum(req(o) for o in same)), len(h6) / max(1, len(same) / 4) if same else 0, float(any(links[o] & links[p] for o in d1)),
            math.log2(1 + len(old)), float(bool(old_h)), math.log2(1 + sum(req(o) for o in old))]
EN = ["same-subject posts, 24h", "same-subject posts, 6h", "requests on them", "subject speeding up", "shares a link", "author's earlier posts in our feed", "author had a Helpful-noted post 2+ days ago", "requests on the author's earlier posts"]
E_ = np.array([extra(p) for p in P], float)
for i, k in enumerate(EN):
    on = E_[:, i] > 0; print(f"  {k}: any {on.sum()} posts, Helpful-noted {y[on].mean() if on.any() else 0:.1%}, none {y[~on].mean():.1%}; AUC {roc_auc_score(y, E_[:, i]):.3f}")
def held(Z):
    o = np.zeros(len(P))
    for d in order: o[day == d] = fit(Z[day != d], y[day != d]).predict_proba(Z[day == d])[:, 1]
    return o
def forward(Z):
    o = np.full(len(P), np.nan)
    for d in order[len(order) // 2:]: o[day == d] = fit(Z[day < d], y[day < d]).predict_proba(Z[day == d])[:, 1]
    m = ~np.isnan(o); return roc_auc_score(y[m], o[m])
req0 = np.array([x_at(p, 0) for p in P], float)
sets = {"four signals at 5 min": XT[5], "+ subject": np.hstack([XT[5], E_[:, :5]]), "+ author": np.hstack([XT[5], E_[:, 5:]]), "+ both": np.hstack([XT[5], E_]), "at first sight": req0, "at first sight + both": np.hstack([req0, E_])}
base_ = held(XT[5])
for k, Z in sets.items():
    o = held(Z); diff = [roc_auc_score(y[i], o[i]) - roc_auc_score(y[i], base_[i]) for i in (rng.integers(0, len(P), len(P)) for _ in range(300)) if y[i].any()]
    top_ = y[np.argsort(-o)[: 20 * len(order)]].mean()
    print(f"  {k}: AUC {roc_auc_score(y, o):.3f}, against the four signals {np.mean(diff):+.3f} (95% {np.percentile(diff, 2.5):+.3f} to {np.percentile(diff, 97.5):+.3f}); earlier days only {forward(Z):.3f}; best 20 a day {top_:.1%}")


print("\n== keep free places for posts over the line? early posts always go; the rest only while more than K places are free")
cut = np.sort(o4[5])[::-1][20 * len(order)]; score = dict(zip(P, o4[5])); strong = np.sort(o4[5])[::-1][8 * len(order)]
E5 = [(ts(first[p]) + 300, p, "early") for p in P if score[p] > cut]
RQ = [(t, p, "rule") for p in P if score[p] <= cut and (t := rule_now(p))]; taken = {p for _, p, _ in RQ}
FL = [(ts(first[p]) + 60, p, "fill") for p in P if float(first[p].get("demand") or 0) >= 1 - 1e-6]
def slots(k_rule, k_fill, k_mid, chance_of_note, seed):
    g = np.random.default_rng(seed); luck = {p: g.random() < chance_of_note for p in P}; used, got, tried_ = [], [], set()
    for t, p, kind in sorted(E5 + RQ + FL):
        used = [u for u in used if t - u < 86400]; free = 10 - len(used)
        need = {"rule": k_rule, "fill": k_fill, "early": 0 if score[p] > strong else k_mid}[kind]
        if p in tried_ or free <= need: continue
        tried_.add(p)
        if luck[p]: used.append(t); got.append((p, kind, (t - ts(first[p])) / 60 + 4))
    return got
def tell(name, args, base=None):
    runs = [slots(*args, s) for s in range(60)]; per = np.zeros(len(order)); idx = {d: i for i, d in enumerate(order)}
    for r in runs:
        for p, _, m_ in r: per[idx[first[p]["ts"][:10]]] += (p in helpful) * speed(m_) / .078 / len(runs)
    n = len(order); k = np.mean([len(r) for r in runs]) / n; h = np.mean([sum(p in helpful for p, *_ in r) for r in runs]) / n
    mix = Counter(kind for r in runs for _, kind, _ in r); tot = sum(mix.values()) or 1; diff = ""
    if base is not None:
        b = [np.mean((per - base)[rng.integers(0, n, n)]) for _ in range(2000)]; diff = f"; against today's rule {np.mean(per - base):+.2f} (95% {np.percentile(b, 2.5):+.2f} to {np.percentile(b, 97.5):+.2f})"
    print(f"  {name}: {k:.1f} notes a day ({k * 7:.0f} a week), on Helpful-noted posts {h:.2f} a day, weighted by speed {per.mean():.2f}{diff}; mix {({a: round(c / tot, 2) for a, c in mix.items()})}")
    return per
for c_ in (.5, .25):
    print(f" one pick in {1 / c_:.0f} becomes a note"); base = tell("today: rule 0, fills 3", (0, 3, 0, c_))
    for nm, a in (("no fills", (0, 10, 0)), ("fills 5", (0, 5, 0)), ("rule 2, fills 5", (2, 5, 0)), ("rule 3, fills 5", (3, 5, 0)), ("rule 5, fills 7", (5, 7, 0)), ("early only", (10, 10, 0)),
                  ("rule 3, fills 5, weaker early 2", (3, 5, 2)), ("weaker early 2 only", (0, 3, 2)), ("fills 0", (0, 0, 0))): tell(nm, (*a, c_), base)
