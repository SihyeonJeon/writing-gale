"""How other API note writers pick posts and write, against our own ledger. Aggregates only, no text.

    python3 tools/compare_writers.py data/ledger.jsonl <our writer id> <comma-separated writer ids, best first>
"""
import csv, io, json, re, sys, tempfile, urllib.request, zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

csv.field_size_limit(10**9)
BASE = "https://ton.twimg.com/birdwatch-public-data/{d:%Y/%m/%d}/{kind}/{kind}-{i:05d}.zip"
own, writers = sys.argv[2], [w for w in sys.argv[3].split(",") if w]
START = 1796083200000  # 2026-12-01 UTC
H, NH = "CURRENTLY_RATED_HELPFUL", "CURRENTLY_RATED_NOT_HELPFUL"
made = lambda pid: (int(pid) >> 22) + 1288834974657
ms = lambda iso: datetime.fromisoformat(iso).timestamp() * 1000
med = lambda v: sorted(v)[len(v) // 2] if v else float("nan")
pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "-"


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
    raise SystemExit(f"no {kind} file")


pool = ThreadPoolExecutor(3)
F = {k: pool.submit(files, k) for k in ("notes", "noteStatusHistory", "batSignals")}


def rows(kind):
    for path in F[kind].result():
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                with z.open(name) as f:
                    yield from csv.DictReader(io.TextIOWrapper(f, "utf-8", newline=""), delimiter="\t")


ids = set(writers) | {own}
notes = [r for r in rows("notes") if r["noteAuthorParticipantId"] in ids and int(r["createdAtMillis"]) >= START]
nid = {r["noteId"] for r in notes}
st = {r["noteId"]: r["currentStatus"] for r in rows("noteStatusHistory") if r["noteId"] in nid}
posts = {r["tweetId"] for r in notes}
feed = {r["tweetId"]: {k: int(float(r.get(f"api{k}FeedEligibleAtMillis") or -1)) for k in ("Small", "Large", "Xl")} for r in rows("batSignals") if r["tweetId"] in posts}
by = defaultdict(list)
for r in notes:
    r["t"], r["s"] = int(r["createdAtMillis"]), st.get(r["noteId"])
    by[r["noteAuthorParticipantId"]].append(r)
for v in by.values():
    v.sort(key=lambda r: r["t"])
last = max(r["t"] for r in notes)

led = [json.loads(l) for l in open(sys.argv[1]) if l.strip().endswith("}")]
first, snaps, res = {}, defaultdict(list), defaultdict(list)
SKIP = {"seen", "feed_observed", "run_summary", "research_completed", "qualified"}
for r in led:
    p = r.get("post_id")
    if r["decision"] in ("seen", "feed_observed"):
        t = ms(r["ts"]); m = r.get("post_public_metrics") or {}
        snaps[p].append((t, 2 ** float(r.get("demand") or 0) - 1, float(r.get("views_24h") or 0), float(r.get("age_h") or 0), float(m.get("impression_count") or 0)))
        if r["decision"] == "seen":
            first.setdefault(p, r)
    elif r["decision"] not in SKIP:
        res[p].append((ms(r["ts"]), "full" if "number of AI API notes" in str(r.get("error")) else r["decision"]))
led0 = min(ms(r["ts"]) for r in first.values())


def qualifies(p):
    s = snaps[p]; t0, r0 = s[0][:2]
    return next((t for t, q, v, a, _ in s if a < 8 and q >= 1 - 1e-6 and ((t - t0 <= 7200000 and q - r0 >= 1 - 1e-6) or q >= 4 - 1e-6 or 10 ** v >= 1e6)), None)


def near(p, t):
    """Our last snapshot of the post before that moment, if we had one."""
    return next((x for x in reversed(snaps.get(p, [])) if x[0] <= t), None)


URL = re.compile(r"https?://\S+")
def shape(r):
    text, urls = r["summary"], URL.findall(r["summary"])
    sites = {urlparse(u).netloc.removeprefix("www.").lower() for u in urls}
    body = URL.sub("", text).strip(); lead = re.split(r"(?<=[.!?])\s", body)[0]
    neg = r"\b(not|no|never|false|fake|isn't|wasn't|didn't|doesn't|incorrect|untrue|misleading|fabricated|satire|parody|AI-generated|old|from \d{4})\b"
    return {"chars": len(body), "words in first sentence": len(lead.split()), "sentences": len(re.findall(r"[.!?](\s|$)", body)), "links": len(urls), "sites": len(sites),
            "first sentence negates": bool(re.search(neg, lead, re.I)), "links x.com": any(s in ("x.com", "twitter.com") for s in sites),
            "has a digit": bool(re.search(r"\d", body)), "has a quotation": bool(re.search(r"[\"“”]", body)), "media tag": r.get("misleadingManipulatedMedia") == "1",
            "factual tag": r.get("misleadingFactualError") == "1", "context tag": r.get("misleadingMissingImportantContext") == "1", "outdated tag": r.get("misleadingOutdatedInformation") == "1",
            "wikipedia": any("wikipedia" in s for s in sites), "gov or edu": any(re.search(r"\.(gov|edu|mil)(\.|$)", s) for s in sites)}


name = {w: f"#{i + 1}" for i, w in enumerate(writers)} | {own: "us"}
print("== growth: notes per UTC day; Helpful/Not Helpful among the first 50 notes and after")
for w in writers + [own]:
    v = by[w]; c = Counter(datetime.fromtimestamp(r["t"] / 1000, timezone.utc).strftime("%d") for r in v)
    f, g = v[:50], v[50:]
    n = lambda x, s: sum(r["s"] == s for r in x)
    print(f"  {name[w]}: {len(v)} notes; first 50: {n(f, H)}/{n(f, NH)}; after: {n(g, H)}/{n(g, NH)} of {len(g)}; per day " + " ".join(f"{d}:{c[d]}" for d in sorted(c)))

print("\n== what separates Helpful from the rest: all listed writers, settled period only")
LIM = ((5, "0-5"), (15, "5-15"), (30, "15-30"), (60, "30-60"), (120, "60-120"), (240, "120-240"), (1e12, "240+"))
def delay(r):
    x = feed.get(r["tweetId"], {}).get("Xl", -1)
    return (r["t"] - x) / 60000 if x > 0 else None
def bucket(r):
    d = delay(r)
    return None if d is None else next(l for m, l in LIM if d < m)
old = lambda r: r["t"] < last - 2 * 86400000
def table(title, sets, key):
    print(f"  {title}")
    for lab, v in sets:
        c = defaultdict(Counter)
        for r in v:
            if (k := key(r)) is not None:
                c[k]["n"] += 1; c[k][r["s"]] += 1
        print(f"    {lab}: " + "; ".join(f"{k}: {c[k][H]}/{c[k][NH]} of {c[k]['n']} ({100 * c[k][H] / c[k]['n']:.1f}%/{100 * c[k][NH] / c[k]['n']:.1f}%)" for k in sorted(c, key=lambda k: [l for _, l in LIM].index(k) if k in [l for _, l in LIM] else str(k))))
early = [r for w in writers for r in by[w][:50] if old(r)]
rest = [r for w in writers for r in by[w][50:] if old(r)]
sets = (("first 50 notes", early), ("later notes", rest), ("us", [r for r in by[own] if old(r)]))
table("Helpful/Not Helpful by minutes from feed entry to note", sets, bucket)
table("by post age at note", sets, lambda r: next(l for m, l in ((2, "0-2h"), (4, "2-4h"), (8, "4-8h"), (16, "8-16h"), (1e9, "over 16h")) if (r["t"] - made(r["tweetId"])) / 3600000 < m))
base = defaultdict(Counter)
for r in early + rest:
    if (b := bucket(r)):
        base[b]["n"] += 1; base[b][r["s"]] += 1
mine_ = [b for r in by[own] if old(r) and (b := bucket(r))]
print(f"  us: {len(mine_)} notes; expected at the others' rates for the same minutes: Helpful {sum(base[b][H] / base[b]['n'] for b in mine_):.1f}, Not Helpful {sum(base[b][NH] / base[b]['n'] for b in mine_):.1f}; "
      f"if all within 15 min: Helpful {len(mine_) * (base['0-5'][H] + base['5-15'][H]) / (base['0-5']['n'] + base['5-15']['n']):.1f}")
print("  within-writer check (each writer's own fast and slow notes; Mantel-Haenszel odds ratio, Helpful, within 15 min against over 60 min):", end=" ")
num = den = 0; used = 0
for w in writers:
    f = [r["s"] == H for r in by[w] if old(r) and (d := delay(r)) is not None and d < 15]; g = [r["s"] == H for r in by[w] if old(r) and (d := delay(r)) is not None and d >= 60]
    if f and g:
        n_ = len(f) + len(g); num += sum(f) * (len(g) - sum(g)) / n_; den += sum(g) * (len(f) - sum(f)) / n_; used += 1
print(f"{num / den if den else float('nan'):.2f} over {used} writers")
print("  writers with 30+ notes, by share of notes within 15 min:")
rk = sorted(([sum((delay(r) or 1e9) < 15 for r in v) / len(v), sum(r["s"] == H for r in v), sum(r["s"] == NH for r in v), len(v)] for w in writers if len(v := [r for r in by[w] if old(r)]) >= 30), reverse=True)
for i in range(3):
    g = rk[i * len(rk) // 3:(i + 1) * len(rk) // 3]
    print(f"    third {i + 1} ({pct(sum(x[0] for x in g), len(g))} fast): {len(g)} writers, Helpful {sum(x[1] for x in g) / sum(x[3] for x in g):.1%}, Not Helpful {sum(x[2] for x in g) / sum(x[3] for x in g):.1%}")
S = {r["noteId"]: shape(r) for r in notes}
table("by number of source sites", sets, lambda r: min(S[r["noteId"]]["sites"], 3))
table("by note length", sets, lambda r: next(l for m, l in ((120, "a <120"), (180, "b 120-180"), (240, "c 180-240"), (9999, "d 240+")) if S[r["noteId"]]["chars"] < m))
table("by script of the note", sets, lambda r: "Japanese" if re.search("[ぁ-んァ-ン]", r["summary"]) else "Arabic" if re.search("[؀-ۿ]", r["summary"]) else "Latin" if re.search("[a-zA-Z]{4}", URL.sub("", r["summary"])) else "other")

print("\n== timing and picks (medians); requests and views from our own snapshots before their note")
for w in writers + [own]:
    v = [r for r in by[w] if r["t"] > led0]
    sn = [(r, x) for r in v if (x := near(r["tweetId"], r["t"]))]
    xl = [(r["t"] - feed[r["tweetId"]]["Xl"]) / 60000 for r in v if feed.get(r["tweetId"], {}).get("Xl", -1) > 0]
    print(f"  {name[w]}: post age {med([(r['t'] - made(r['tweetId'])) / 3600000 for r in v]):.1f}h, {med(xl):.0f} min after XL entry (within 15 min {pct(sum(x <= 15 for x in xl), len(xl))}), "
          f"in our ledger {pct(sum(r['tweetId'] in first for r in v), len(v))}; requests 0/1/2-3/4+: "
          + "/".join(pct(sum(lo <= round(x[1]) <= hi for _, x in sn), len(sn)) for lo, hi in ((0, 0), (1, 1), (2, 3), (4, 999)))
          + f"; projected views 1M+ {pct(sum(x[2] >= 6 for _, x in sn), len(sn))}; later in small feed {pct(sum(feed.get(r['tweetId'], {}).get('Small', -1) > 0 for r in v), len(v))}")

print("\n== all these teams' notes: Helpful / Not Helpful by what we could see before their note")
tab = defaultdict(Counter)
for w in writers:
    for r in by[w]:
        x = near(r["tweetId"], r["t"])
        if not x or r["t"] > last - 2 * 86400000:
            continue
        q = round(x[1]); d0 = snaps[r["tweetId"]][0]
        keys = [f"requests {'0' if q == 0 else '1' if q == 1 else '2-3' if q < 4 else '4+'}", f"projected views {'<100k' if x[2] < 5 else '100k-1M' if x[2] < 6 else '1M+'}",
                f"growing {x[1] - d0[1] >= 1 - 1e-6}", f"age {'<4h' if x[3] < 4 else '4-8h' if x[3] < 8 else '8-24h' if x[3] < 24 else '24h+'}",
                f"our rule picks it by then {bool((k := qualifies(r['tweetId'])) and k <= r['t'])}", f"media {float(first[r['tweetId']].get('media') or 1) > 1}"]
        for k in keys:
            tab[k]["n"] += 1; tab[k][r["s"]] += 1
for k in sorted(tab):
    print(f"  {k}: n={tab[k]['n']}, H {tab[k][H] / tab[k]['n']:.1%}, NH {tab[k][NH] / tab[k]['n']:.1%}")

print("\n== posts where these teams earned Helpful: what happened on our side")
won = {}
for w in writers:
    for r in by[w]:
        if r["s"] == H and r["t"] > led0 + 86400000:
            won.setdefault(r["tweetId"], r["t"]); won[r["tweetId"]] = min(won[r["tweetId"]], r["t"])
out = Counter(); lead = []
for p, t in won.items():
    if p not in first:
        out["never in our feed"] += 1; continue
    lead.append((t - ms(first[p]["ts"])) / 60000); q = qualifies(p)
    done = res[p][-1][1] if res[p] else None
    age0 = snaps[p][0][3]
    out[(f"we wrote" if done == "submitted" else f"researched, ended: {done}" if done else "never researched: " + ("rule picks it before their note" if q and q <= t else "rule picks it later" if q else "older than 8h at first sight" if age0 >= 8 else "rule never picks it"))] += 1
print(f"  {len(won)} posts; we saw them first by (median) {med(lead):.0f} min")
for k, n in out.most_common():
    print(f"  {n}: {k}")

print("\n== note form (share or median), each team and us; then Helpful against the rest inside the teams")
S = {r["noteId"]: shape(r) for r in notes}
keys = list(next(iter(S.values())))
agg = lambda v, k: (f"{pct(sum(S[r['noteId']][k] for r in v), len(v))}" if isinstance(S[v[0]["noteId"]][k], bool) else f"{med([S[r['noteId']][k] for r in v])}") if v else "-"
for k in keys:
    allw = [r for w in writers for r in by[w]]
    print(f"  {k}: " + " ".join(f"{name[w]}={agg(by[w], k)}" for w in writers + [own]) + f" | teams' Helpful {agg([r for r in allw if r['s'] == H], k)}, Not Helpful {agg([r for r in allw if r['s'] == NH], k)}, unrated {agg([r for r in allw if r['s'] not in (H, NH)], k)}")
print("\n== sites cited most in the teams' Helpful notes, and ours")
for lab, v in (("teams, Helpful", [r for w in writers for r in by[w] if r["s"] == H]), ("us, all", by[own])):
    c = Counter(s for r in v for s in {urlparse(u).netloc.removeprefix("www.").lower() for u in URL.findall(r["summary"])})
    print(f"  {lab} ({len(v)}): " + ", ".join(f"{s} {n}" for s, n in c.most_common(25)))

print("\n== same post, us and a team")
mine = {r["tweetId"]: r for r in by[own]}
pairs = [(r, mine[r["tweetId"]]) for w in writers for r in by[w] if r["tweetId"] in mine]
print(f"  {len(pairs)} pairs; team H/NH {sum(a['s'] == H for a, _ in pairs)}/{sum(a['s'] == NH for a, _ in pairs)}, ours {sum(b['s'] == H for _, b in pairs)}/{sum(b['s'] == NH for _, b in pairs)}; team first in {pct(sum(a['t'] < b['t'] for a, b in pairs), len(pairs))}, median gap {med([(b['t'] - a['t']) / 60000 for a, b in pairs]):.0f} min")
