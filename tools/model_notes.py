"""Of several notes on one post, which becomes Helpful? The post is held fixed, so only the note and its timing differ.

Every public note since START on posts with two or more notes. Pairs of (Helpful, not Helpful) notes on the same post,
logistic on the difference of their features, posts split by day. Then the same with (Not Helpful, other) pairs, and where
our own notes sit. Aggregates only.   python tools/model_notes.py <our writer id>
"""
import csv, io, math, re, sys, tempfile, time, urllib.request, warnings, zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse
import numpy as np
from sklearn.linear_model import LogisticRegression

csv.field_size_limit(10**9); warnings.filterwarnings("ignore"); T0 = time.time(); own = sys.argv[1]
BASE = "https://ton.twimg.com/birdwatch-public-data/{d:%Y/%m/%d}/{kind}/{kind}-{i:05d}.zip"
START = datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp() * 1000
H, NH = "CURRENTLY_RATED_HELPFUL", "CURRENTLY_RATED_NOT_HELPFUL"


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


pool = ThreadPoolExecutor(3); F = {k: pool.submit(files, k) for k in ("userEnrollment", "notes", "noteStatusHistory")}
def rows(kind):
    for p in F[kind].result():
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                with z.open(n) as f: yield from csv.DictReader(io.TextIOWrapper(f, "utf-8", newline=""), delimiter="\t")


api = {r["participantId"] for r in rows("userEnrollment") if r["enrollmentState"].startswith("api")}
notes = [r for r in rows("notes") if int(r["createdAtMillis"]) >= START and r["classification"] == "MISINFORMED_OR_POTENTIALLY_MISLEADING"]
ids = {r["noteId"] for r in notes}; st = {r["noteId"]: r["currentStatus"] for r in rows("noteStatusHistory") if r["noteId"] in ids}
last = max(int(r["createdAtMillis"]) for r in notes); by = defaultdict(list)
for r in notes: by[r["tweetId"]].append(r)
for v in by.values(): v.sort(key=lambda r: int(r["createdAtMillis"]))

URL = re.compile(r"https?://\S+")
NEG = re.compile(r"\b(not|no|never|false|fake|isn't|wasn't|didn't|doesn't|incorrect|untrue|misleading|fabricated)\b", re.I)
HEDGE = re.compile(r"\b(may|might|could|appears?|seems?|likely|possibly|unclear|unverified|no evidence|not confirmed|cannot be|alleged(ly)?|reportedly|however|although)\b", re.I)
AI = re.compile(r"\b(AI[- ]generated|generated (by|with|using) AI|deepfake|satir\w+|parody)\b", re.I)
OLD = re.compile(r"\b(from (19|20)\d{2}|old (video|photo|image|footage)|years ago|dates? (from|back)|taken in|filmed in|recorded in)\b", re.I)
NEWS = re.compile(r"(reuters|apnews|bbc|cnn|nytimes|washingtonpost|theguardian|npr|cbsnews|nbcnews|abcnews|politico|bloomberg|wsj|forbes|usatoday|aljazeera|france24|dw\.com)")
FACT = re.compile(r"(snopes|politifact|factcheck|fullfact|leadstories|afp|checkyourfact|boomlive|altnews)")
NAMES = ["order on the post", "minutes after the first note", "API writer", "length", "sentences", "words in first sentence", "links", "separate sites", "x.com link", "Wikipedia", "gov or edu", "large news site", "fact-checking site", "digits", "quotation", "first sentence negates", "hedging words",
         "says AI or satire", "says old footage", "speaks of 'this post'", "says 'false' or 'misleading'", "tag: factual error", "tag: manipulated media", "tag: missing context", "tag: outdated", "tag: satire", "tag: unverified as fact", "about media"]
def feats(r, i, t0):
    s = r["summary"]; u = URL.findall(s); sites = {urlparse(x.rstrip(").,")).netloc.removeprefix("www.").lower() for x in u}; body = URL.sub("", s).strip(); lead = re.split(r"(?<=[.!?。])\s*", body)[0]
    f = lambda k: float(r.get(k) == "1"); any_ = lambda rx: float(any(re.search(rx, x) for x in sites))
    return [math.log2(1 + i), math.log10(1 + (int(r["createdAtMillis"]) - t0) / 60000), float(r["noteAuthorParticipantId"] in api), math.log2(20 + len(body)), len(re.findall(r"[.!?。](\s|$)", body)), min(len(lead.split()), 60), min(len(u), 6), min(len(sites), 5),
            any_(r"^(x|twitter)\.com$"), any_("wikipedia"), any_(r"\.(gov|edu|mil)(\.|$)"), any_(NEWS), any_(FACT), float(bool(re.search(r"\d", body))), float(bool(re.search(r"[\"“”]", body))), float(bool(NEG.search(lead))), min(len(HEDGE.findall(body)), 4),
            float(bool(AI.search(body))), float(bool(OLD.search(body))), float(bool(re.search(r"\b(this|the) (post|claim|tweet)\b", body, re.I))), float(bool(re.search(r"\b(false|misleading)\b", body, re.I))), f("misleadingFactualError"), f("misleadingManipulatedMedia"), f("misleadingMissingImportantContext"),
            f("misleadingOutdatedInformation"), f("misleadingSatire"), f("misleadingUnverifiedClaimAsFact"), f("isMediaNote")]


multi = {p: v for p, v in by.items() if len(v) > 1 and int(v[-1]["createdAtMillis"]) < last - 3 * 86400000}
print(f"{len(notes)} notes since Nov 1 on {len(by)} posts; {len(multi)} posts with two or more, settled; Helpful {sum(s == H for s in st.values())}, Not Helpful {sum(s == NH for s in st.values())}")
X = {}; meta = {}
for p, v in multi.items():
    t0 = int(v[0]["createdAtMillis"])
    for i, r in enumerate(v): X[r["noteId"]] = feats(r, i, t0); meta[r["noteId"]] = r


def pairs(win, only_api=False):
    D, day, w = [], [], []
    for p, v in multi.items():
        g = [r["noteId"] for r in v if not only_api or r["noteAuthorParticipantId"] in api]
        a = [n for n in g if st.get(n) == win]; b = [n for n in g if st.get(n) not in (H, NH)] if win == NH else [n for n in g if st.get(n) != H]
        for n in a[:3]:
            for m in b[:5]: D.append(np.subtract(X[n], X[m])); day.append(int(v[0]["createdAtMillis"]) // 86400000); w.append(1 / (min(len(a), 3) * min(len(b), 5)))
    return np.array(D), np.array(day), np.array(w)


def study(title, D, day, w, drop=()):
    use = [i for i, n in enumerate(NAMES) if n not in drop and D[:, i].std() > 0]; Z = D[:, use] / D[:, use].std(0); posts = w.sum()
    sign = np.where(np.arange(len(Z)) % 2 == 0, 1.0, -1.0); y = sign > 0; S = Z * sign[:, None]
    fit = lambda m, c=None: LogisticRegression(C=.1, fit_intercept=False, max_iter=500).fit(S[m][:, c] if c is not None else S[m], y[m], sample_weight=w[m])
    cut = np.quantile(day, .6); tr, te = day <= cut, day > cut
    acc = lambda c=None: np.average((fit(tr, c).decision_function(Z[te][:, c] if c is not None else Z[te]) > 0), weights=w[te])
    print(f"\n== {title}: {posts:.0f} posts, {len(D)} pairs")
    if len(D) < 60: print("  too few"); return
    col = [NAMES[i] for i in use]; T = [col.index(n) for n in ("order on the post", "minutes after the first note") if n in col]; W = [i for i in range(len(col)) if i not in T]
    print(f"  right about which note, on later days (coin toss 50%): all {acc():.1%}; timing alone {acc(T):.1%}; the note alone {acc(W):.1%}")
    b, b1, b2 = fit(np.ones(len(Z), bool)).coef_[0], fit(tr).coef_[0], fit(te).coef_[0]
    rng = np.random.default_rng(0); U = np.unique(day); at = {d: np.where(day == d)[0] for d in U}
    B = np.array([fit(np.concatenate([at[d] for d in rng.choice(U, len(U))])).coef_[0] for _ in range(60)]); se = B.std(0)
    for i in sorted(range(len(col)), key=lambda i: -abs(b[i] / se[i])):
        diff = D[:, use[i]]; d_ = diff != 0
        if abs(b[i] / se[i]) >= 2: print(f"    {b[i]:+.2f} (z {b[i] / se[i]:+.1f}, halves {b1[i]:+.2f}/{b2[i]:+.2f})  {col[i]}; higher in the winner in {np.average(diff[d_] > 0, weights=w[d_]):.0%} of the pairs that differ")


jobs = [("Helpful against the rest, all writers", H, False), ("Helpful against the rest, API writers only", H, True), ("Not Helpful against the unresolved, all writers", NH, False), ("Not Helpful against the unresolved, API writers only", NH, True)]
for t, s, a in jobs: study(t, *pairs(s, a), drop=("API writer",) if a else ())

mine = [r for r in notes if r["noteAuthorParticipantId"] == own]; pos = {r["noteId"]: (i, int(v[0]["createdAtMillis"])) for p, v in by.items() for i, r in enumerate(v)}
new = [r for r in notes if r["noteAuthorParticipantId"] in api and int(r["createdAtMillis"]) < last - 3 * 86400000 and int(r["createdAtMillis"]) > last - 21 * 86400000]
me, good, poor = (np.array([feats(r, *pos[r["noteId"]]) for r in v]) for v in (mine, [r for r in new if st.get(r["noteId"]) == H], [r for r in new if st.get(r["noteId"]) == NH]))
print(f"\n== our {len(me)} notes beside API writers' Helpful ({len(good)}) and Not Helpful ({len(poor)}) notes of the last three weeks, means")
sd = np.vstack([good, poor]).std(0)
for i in np.argsort(-np.abs((me.mean(0) - good.mean(0)) / np.where(sd > 0, sd, 1))): print(f"    {NAMES[i]}: ours {me[:, i].mean():.2f}, Helpful {good[:, i].mean():.2f}, Not Helpful {poor[:, i].mean():.2f}")
others = [len(by[r["tweetId"]]) for r in mine]; print("  notes on the posts we wrote on:", dict(sorted(Counter(others).items())), "; a note on it became Helpful:", sum(any(st.get(x["noteId"]) == H for x in by[r["tweetId"]]) for r in mine), "; ours was first:", sum(pos[r["noteId"]][0] == 0 for r in mine))

print("\n== is it the writer's habit or the note? API writers")
who = Counter(meta[n]["noteAuthorParticipantId"] for n in X if st.get(n) == H and meta[n]["noteAuthorParticipantId"] in api); lead_ = [w for w, _ in who.most_common(3)]
print("  Helpful notes on shared posts, the most prolific writers' share:", [f"{who[w] / sum(who.values()):.0%}" for w in lead_])
prof = defaultdict(list)
for r in new: prof[r["noteAuthorParticipantId"]].append(r)
K = [NAMES.index(k) for k in ("links", "tag: missing context", "tag: unverified as fact", "tag: factual error", "tag: manipulated media", "length")]
print("  the ten writers with most Helpful notes, last three weeks: notes, Helpful share, Not Helpful share | " + ", ".join(NAMES[k] for k in K))
for w, v in sorted(prof.items(), key=lambda t: -sum(st.get(r["noteId"]) == H for r in t[1]))[:10]:
    M = np.array([feats(r, *pos[r["noteId"]]) for r in v]); print(f"    {len(v)}, {np.mean([st.get(r['noteId']) == H for r in v]):.1%}, {np.mean([st.get(r['noteId']) == NH for r in v]):.1%} | " + ", ".join(f"{M[:, k].mean():.2f}" for k in K))
def pairs_without(skip):
    D, day, w = [], [], []
    for p, v in multi.items():
        g = [r["noteId"] for r in v if r["noteAuthorParticipantId"] in api and r["noteAuthorParticipantId"] not in skip]
        a = [n for n in g if st.get(n) == H]; b = [n for n in g if st.get(n) != H]
        for n in a[:3]:
            for m in b[:5]: D.append(np.subtract(X[n], X[m])); day.append(int(v[0]["createdAtMillis"]) // 86400000); w.append(1 / (min(len(a), 3) * min(len(b), 5)))
    return np.array(D), np.array(day), np.array(w)
study("Helpful against the rest on one post, three most prolific writers left out", *pairs_without(set(lead_)), drop=("API writer",))
rng = np.random.default_rng(1)
for title, win in (("same writer: a Helpful note against that writer's unresolved ones of the same two days", H), ("same writer: a Not Helpful note against that writer's unresolved ones", NH)):
    D, day, w = [], [], []; FE = {}
    fx = lambda r: FE.setdefault(r["noteId"], feats(r, *pos[r["noteId"]]))
    for a, v in prof.items():
        d = lambda r: int(r["createdAtMillis"]) // 86400000
        good_ = [r for r in v if st.get(r["noteId"]) == win]; rest = defaultdict(list)
        for r in v:
            if st.get(r["noteId"]) not in (H, NH): rest[d(r)].append(r)
        good_ = [good_[j] for j in rng.permutation(len(good_))[:60]]  # no writer counts more than 60 times
        for r in good_:
            c = rest[d(r)] + rest[d(r) - 1]
            for m in (c[j] for j in rng.permutation(len(c))[:4]): D.append(np.subtract(fx(r), fx(m))); day.append(d(r)); w.append(1 / min(len(c), 4))
    study(title, np.array(D), np.array(day), np.array(w), drop=("API writer",))
print(f"done in {time.time() - T0:.0f}s")
