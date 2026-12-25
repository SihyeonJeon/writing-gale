"""Our notes against the other notes on the same posts: is it the posts we take, or the notes we write? Public data, counts only.

    python tools/check_same_post.py <our writer id>
"""
import csv, html, io, os, random, re, subprocess, sys, tempfile, time, urllib.request, zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

csv.field_size_limit(10**9); T0 = time.time(); own = sys.argv[1]; rnd = random.Random(1)
BASE = "https://ton.twimg.com/birdwatch-public-data/{d:%Y/%m/%d}/{kind}/{file}-{i:05d}.zip"
START = int(datetime(2026, 12, 11, tzinfo=timezone.utc).timestamp() * 1000)
H, NH, MIS = "CURRENTLY_RATED_HELPFUL", "CURRENTLY_RATED_NOT_HELPFUL", "MISINFORMED_OR_POTENTIALLY_MISLEADING"
url = lambda kind, d, i: BASE.format(d=d, kind=kind, file="ratings" if kind == "noteRatings" else kind, i=i)


def exists(kind, d, i):
    try: urllib.request.urlopen(urllib.request.Request(url(kind, d, i), method="HEAD")); return True
    except Exception: return False


def files(kind):
    for back in range(6):
        d = datetime.now(timezone.utc) - timedelta(days=back)
        if exists(kind, d, 0):
            with ThreadPoolExecutor(16) as ex: n = list(ex.map(lambda i: exists(kind, d, i), range(64))).index(False)
            return d, n
    raise SystemExit("no " + kind)


def table(kind, d, i, awk, want=""):
    """One file, narrowed by awk before Python reads it."""
    p = tempfile.mktemp(suffix=".zip")
    for k in range(3):
        try: urllib.request.urlretrieve(url(kind, d, i), p); break
        except Exception:
            if k == 2: raise
            time.sleep(3)
    q = subprocess.run(f"unzip -p {p} | awk -F'\\t' '{awk}' {want + ' -' if want else ''}", shell=True, capture_output=True, text=True, check=True).stdout; os.remove(p)
    return list(csv.DictReader(io.StringIO(q), delimiter="\t", quoting=csv.QUOTE_NONE))


def load(kind, awk, want="", workers=4):
    d, n = files(kind)
    with ThreadPoolExecutor(workers) as ex: return [r for g in ex.map(lambda i: table(kind, d, i, awk, want), range(n)) for r in g], n


COL = 'NR==1{{for(i=1;i<=NF;i++)c[$i]=i;print;next}} {0}'
with ThreadPoolExecutor(3) as ex:
    A = ex.submit(load, "userEnrollment", COL.format('$c["enrollmentState"] ~ /^api/'))
    B = ex.submit(load, "notes", COL.format(f'$c["createdAtMillis"]>={START}'))
    C = ex.submit(load, "noteStatusHistory", COL.format(f'$c["createdAtMillis"]>={START}'))
    api = {r["participantId"] for r in A.result()[0]}; notes = {r["noteId"]: r for r in B.result()[0]}; st = {r["noteId"]: r["currentStatus"] for r in C.result()[0]}
print(f"{len(notes)} notes since Dec 11, {len(api)} API writers, {time.time() - T0:.0f} s", flush=True)
who = lambda i: notes[i]["noteAuthorParticipantId"]
mis = lambda i: notes[i]["classification"] == MIS
at = lambda i: int(notes[i]["createdAtMillis"])
on = defaultdict(list)
for i, r in notes.items(): on[r["tweetId"]].append(i)
ours = [i for i in notes if who(i) == own and mis(i)]
pool = [i for i in notes if who(i) in api and who(i) != own and mis(i)]
peers = rnd.sample(pool, min(2500, len(pool)))
want = tempfile.mktemp(); open(want, "w").write("\n".join({j for i in ours + peers for j in on[notes[i]["tweetId"]]}))
R, n = load("noteRatings", "NR==FNR{w[$1]=1;next} FNR==1||($1 in w)", want, 8)
print(f"{n} rating files, {len(R)} ratings, {time.time() - T0:.0f} s", flush=True)
by = defaultdict(list)
for r in R: by[r["noteId"]].append(r)
VAL = {"HELPFUL": 1, "SOMEWHAT_HELPFUL": .5, "NOT_HELPFUL": 0}
def score(i):
    v = [VAL[r["helpfulnessLevel"]] for r in by[i] if r["helpfulnessLevel"] in VAL]; return sum(v) / len(v) if v else None
def pct(k, n): return f"{k}/{n} = {100 * k / n:.0f}%" if n else "-"
def mean_ci(v):
    if len(v) < 3: return f"n={len(v)}"
    b = sorted(sum(rnd.choices(v, k=len(v))) / len(v) for _ in range(1000)); return f"{sum(v) / len(v):+.3f} (95% {b[25]:+.3f} to {b[974]:+.3f}, n={len(v)})"
sites = lambda i: len({re.sub(r"^www\.", "", urlparse(u).netloc.lower()) for u in re.findall(r"https?://\S+", html.unescape(notes[i]["summary"]))})
words = lambda i: len(re.sub(r"https?://\S+", "", html.unescape(notes[i]["summary"])))

for name, ids in (("ours", ours), ("other API writers", peers)):
    rest = {i: [j for j in on[notes[i]["tweetId"]] if j != i] for i in ids}; m = len(ids)
    print(f"\n== {name}: {m} notes; Helpful {pct(sum(st.get(i) == H for i in ids), m)}, Not Helpful {pct(sum(st.get(i) == NH for i in ids), m)}")
    print(" the posts, leaving this note out")
    print("  another note says misleading      ", pct(sum(any(mis(j) for j in v) for v in rest.values()), m))
    print("  another such note is Helpful      ", pct(sum(any(mis(j) and st.get(j) == H for j in v) for v in rest.values()), m))
    print("  another such note is Not Helpful  ", pct(sum(any(mis(j) and st.get(j) == NH for j in v) for v in rest.values()), m))
    print("  a note says no note is needed     ", pct(sum(any(not mis(j) for j in v) for v in rest.values()), m))
    oth = [score(j) for v in rest.values() for j in v if mis(j) and len(by[j]) >= 5]
    print("  mean rating of the other notes    ", mean_ci([x for x in oth if x is not None]))
    print(" the notes")
    print("  mean rating of this note          ", mean_ci([score(i) for i in ids if len(by[i]) >= 5 and score(i) is not None]))
    for label, keep in (("any other note", lambda j: True), ("API notes", lambda j: who(j) in api), ("people's notes", lambda j: who(j) not in api)):
        d = []
        for i, v in rest.items():
            o = [score(j) for j in v if mis(j) and keep(j) and len(by[j]) >= 5]; o = [x for x in o if x is not None]
            if o and len(by[i]) >= 5 and score(i) is not None: d.append(score(i) - sum(o) / len(o))
        print(f"  this note minus {label:18}", mean_ci(d))
    x = Counter()
    for i, v in rest.items():
        hs = [j for j in v if mis(j) and st.get(j) == H]
        if hs:
            x["posts"] += 1; x[{H: "this note Helpful", NH: "this note Not Helpful"}.get(st.get(i), "this note waiting")] += 1
            x["Helpful note came first"] += min(map(at, hs)) < at(i); x["fewer than 5 ratings on this note"] += len(by[i]) < 5
            x["fewer sites than the Helpful note"] += sites(i) < sites(hs[0]); x["longer than the Helpful note"] += words(i) > words(hs[0])
    print("  posts where another note is Helpful:", dict(x))
    for cond, f in (("another note is Helpful", lambda v: any(mis(j) and st.get(j) == H for j in v)), ("no other note is Helpful", lambda v: not any(mis(j) and st.get(j) == H for j in v))):
        k = [i for i, v in rest.items() if f(v)]; print(f"  when {cond}: this note Helpful {pct(sum(st.get(i) == H for i in k), len(k))}, Not Helpful {pct(sum(st.get(i) == NH for i in k), len(k))}")
    print(" by who else wrote on the post")
    before = {i: [j for j in v if mis(j) and at(j) < at(i)] for i, v in rest.items()}; after = {i: [j for j in v if mis(j) and at(j) > at(i)] for i, v in rest.items()}
    for label, f in (("nobody else says misleading", lambda i: not before[i] and not after[i]), ("somebody else does", lambda i: before[i] or after[i]), ("somebody did before this note", lambda i: before[i]),
                     ("nobody had before this note", lambda i: not before[i]), ("only later notes", lambda i: after[i] and not before[i]), ("a person did, before", lambda i: any(who(j) not in api for j in before[i])),
                     ("a note says none is needed", lambda i: any(not mis(j) for j in rest[i])), ("such a note came before", lambda i: any(not mis(j) and at(j) < at(i) for j in rest[i]))):
        k = [i for i in ids if f(i)]; sc = [score(i) for i in k if len(by[i]) >= 5 and score(i) is not None]
        print(f"  {label:30} rating {mean_ci(sc)} | Helpful {pct(sum(st.get(i) == H for i in k), len(k))} | Not Helpful {pct(sum(st.get(i) == NH for i in k), len(k))}")
    if name == "ours":
        for i in sorted(ids, key=lambda i: score(i) if score(i) is not None else 9):
            print("  row", i, notes[i]["tweetId"], len(by[i]), "-" if score(i) is None else f"{score(i):.2f}", len(before[i]), len(after[i]), sum(not mis(j) for j in rest[i]), st.get(i, "").replace("CURRENTLY_RATED_", ""))
    late = [(at(i) - ((int(notes[i]["tweetId"]) >> 22) + 1288834974657)) / 3.6e6 for i in ids]; late.sort(); print(f"  hours after the post, median {late[m // 2]:.1f}; ratings per note, median {sorted(len(by[i]) for i in ids)[m // 2]}")
print(f"{time.time() - T0:.0f} s")
