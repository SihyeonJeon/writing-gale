"""What raters said about our notes, against other API writers' notes of the same days. Public data, counts only.

    python tools/check_ratings.py <our writer id>
"""
import csv, io, os, re, subprocess, sys, tempfile, time, urllib.request, zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

csv.field_size_limit(10**9); T0 = time.time(); own = sys.argv[1]
BASE = "https://ton.twimg.com/birdwatch-public-data/{d:%Y/%m/%d}/{kind}/{file}-{i:05d}.zip"
file_of = lambda kind: "ratings" if kind == "noteRatings" else kind
START = datetime(2026, 12, 11, tzinfo=timezone.utc).timestamp() * 1000
H, NH = "CURRENTLY_RATED_HELPFUL", "CURRENTLY_RATED_NOT_HELPFUL"
day = lambda ms: datetime.fromtimestamp(int(ms) / 1000, timezone.utc).strftime("%m-%d")


def first_day(kind):
    for back in range(6):
        d = datetime.now(timezone.utc) - timedelta(days=back)
        try: urllib.request.urlopen(urllib.request.Request(BASE.format(d=d, kind=kind, file=file_of(kind), i=0), method="HEAD")); return d
        except Exception: continue
    raise SystemExit("no " + kind)


def fetch(kind, d, i):
    path = tempfile.mktemp(suffix=".zip")
    try: urllib.request.urlretrieve(BASE.format(d=d, kind=kind, file=file_of(kind), i=i), path); return path
    except Exception: return None


def rows(kind):
    d, i = first_day(kind), 0
    while (p := fetch(kind, d, i)):
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                with z.open(n) as f: yield from csv.DictReader(io.TextIOWrapper(f, "utf-8", newline=""), delimiter="\t")
        os.remove(p); i += 1


with ThreadPoolExecutor(3) as ex:
    A = ex.submit(lambda: {r["participantId"] for r in rows("userEnrollment") if r["enrollmentState"].startswith("api")})
    B = ex.submit(lambda: {r["noteId"]: r for r in rows("notes") if int(r["createdAtMillis"]) >= START and r["classification"] == "MISINFORMED_OR_POTENTIALLY_MISLEADING"})
    C = ex.submit(lambda: [r for r in rows("noteStatusHistory") if int(r["createdAtMillis"]) >= START])
    api, notes, hist = A.result(), B.result(), C.result()
st = {r["noteId"]: r["currentStatus"] for r in hist}; writer = {r["noteId"]: r["noteAuthorParticipantId"] for r in hist}
newest = max(int(r["createdAtMillis"]) for r in notes.values()); print("newest note in the data:", datetime.fromtimestamp(newest / 1000, timezone.utc).strftime("%m-%d %H:%M UTC"))
gone = {n for n in st if n not in notes}  # deleted by their writers: the history keeps them
def share(name, ids):
    n = len(ids); print(f"  {name}: {n} notes  Helpful {100 * sum(st.get(i) == H for i in ids) / max(n, 1):.1f}%  Not Helpful {100 * sum(st.get(i) == NH for i in ids) / max(n, 1):.1f}%")
early = lambda i: START <= int(next_ms[i]) < newest - 3 * 86400000
next_ms = {r["noteId"]: r["createdAtMillis"] for r in hist}
print("== written Dec 11 to three days before the data ends")
A_ = [i for i in st if writer[i] in api and early(i)]
share("ours", [i for i in A_ if writer[i] == own]); share("other API writers", [i for i in A_ if writer[i] != own and i in notes]); share("other API writers, deleted since", [i for i in A_ if writer[i] != own and i in gone])
per = defaultdict(list)
for i in A_: per[writer[i]].append(i)
nh = sorted((100 * sum(st[i] == NH for i in v) / len(v) for w, v in per.items() if len(v) >= 30 and w != own), reverse=True)
print(f"  writers with 30+ notes: {len(nh)}; their Not Helpful share, highest first: {[round(x, 1) for x in nh[:12]]}, median {nh[len(nh) // 2]:.1f}")

ours = {i for i in notes if writer.get(i, notes[i]["noteAuthorParticipantId"]) == own}
tweets = {notes[i]["tweetId"] for i in ours}; same = {i for i, r in notes.items() if r["tweetId"] in tweets}
import random
peers = set(random.Random(1).sample([i for i in A_ if writer[i] != own and i in notes], 3000))
want = tempfile.mktemp(); open(want, "w").write("\n".join(same | peers))
d = first_day("noteRatings"); head = None
def one(i):
    p = fetch("noteRatings", d, i)
    if not p: return None
    q = subprocess.run(f"unzip -p {p} | awk -F'\\t' 'NR==FNR{{w[$1]=1;next}} FNR==1||($1 in w)' {want} -", shell=True, capture_output=True, text=True).stdout; os.remove(p)
    return list(csv.DictReader(io.StringIO(q), delimiter="\t"))
R, i = [], 0
with ThreadPoolExecutor(4) as ex:
    while True:
        got = list(ex.map(one, range(i, i + 4))); R += [r for g in got if g for r in g]; i += 4
        if any(g is None for g in got): break
print(f"rating files read: about {i}; ratings on the notes compared: {len(R)}; {time.time() - T0:.0f} s")
by = defaultdict(list)
for r in R: by[r["noteId"]].append(r)
tags = [k for k in (R[0] if R else {}) if re.match(r"(notHelpful|helpful)[A-Z]", k)]
def tally(ids):
    rs = [r for i in ids for r in by[i]]; lv = Counter(r["helpfulnessLevel"] for r in rs); bad = [r for r in rs if r["helpfulnessLevel"] == "NOT_HELPFUL"]
    t = Counter(k for r in bad for k in tags if k.startswith("notHelpful") and r[k] == "1")
    return len(rs), lv, {k[10:]: f"{100 * n / max(len(bad), 1):.0f}%" for k, n in t.most_common(9)}
for name, ids in (("ours", ours), ("other API writers", peers)):
    n, lv, t = tally(ids); print(f"== {name}: {len(ids)} notes, {n / max(len(ids), 1):.1f} ratings each; {({k: f'{100 * v / max(n, 1):.0f}%' for k, v in lv.items()})}\n   reasons given by those who said not helpful: {t}")
print("== ours, most rated or Not Helpful")
for i in sorted(ours, key=lambda i: (st.get(i) != NH, -len(by[i]))):
    n, lv, t = tally([i])
    if st.get(i) != NH and n < 25: continue
    other = [(("API" if notes[j]["noteAuthorParticipantId"] in api else "person"), st.get(j, "").replace("CURRENTLY_RATED_", "")[:14], len(by[j])) for j in same if j != i and notes[j]["tweetId"] == notes[i]["tweetId"]]
    print(f"  {i} {day(notes[i]['createdAtMillis'])} {st.get(i, '').replace('CURRENTLY_RATED_', '')[:16]} {n} ratings {dict(lv)} {dict(list(t.items())[:5])} | other notes: {other[:6]}")
print(f"{time.time() - T0:.0f} s")
