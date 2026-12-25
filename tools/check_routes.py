"""How notes fare on the posts each picking route takes, by requests at that moment. Our feed log and public data, counts only.

    uv run tools/check_routes.py data/ledger.jsonl <our writer id>
"""
import json, os, random, sys, tempfile, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "src")]
from public_data import COL, load
from selection import early_chance

own, T0, rnd = sys.argv[2], time.time(), random.Random(1)
when = lambda r: datetime.fromisoformat(r["ts"])
req = lambda r: 2 ** float(r.get("demand") or 0) - 1
H, NH, MIS = "CURRENTLY_RATED_HELPFUL", "CURRENTLY_RATED_NOT_HELPFUL", "MISINFORMED_OR_POTENTIALLY_MISLEADING"
first, route = {}, defaultdict(dict)
for line in open(sys.argv[1]):
    if '"seen"' not in line and '"feed_observed"' not in line: continue
    try: r = json.loads(line)
    except json.JSONDecodeError: continue
    if r.get("decision") not in ("seen", "feed_observed") or r["ts"] < "2026-12-09": continue
    p = r["post_id"]
    if p not in first:
        if r["decision"] != "seen" or float(r.get("age_h") or 99) >= 8: continue
        first[p] = {k: r.get(k) for k in ("ts", "demand", "views_24h", "post_public_metrics", "author_public_metrics", "age_h", "lang")}
    s0 = first[p]; wait = (when(r) - when(s0)).total_seconds() / 60; n = req(r)
    if wait > 120: continue
    big = 10 ** float(r.get("views_24h") or 0) >= 1e6; got = route[p]
    if "early" not in got and 4 <= wait <= 45:
        try: c = early_chance(r.get("post_public_metrics") or {}, n, s0, when(r)) or 0
        except Exception: c = 0
        if c >= .14: got["early"] = (n, big, r["ts"])
    if n > 1 - 1e-6:
        if "requests" not in got and (n - req(s0) >= 1 - 1e-6 or n >= 4 - 1e-6): got["requests"] = (n, big, r["ts"])
        if "reach" not in got and big: got["reach"] = (n, big, r["ts"])
        if "fill" not in got and wait <= 30: got["fill"] = (n, big, r["ts"])
print(f"{len(first)} posts in the feed since Dec 9, {time.time() - T0:.0f} s", flush=True)
want = tempfile.mktemp(); open(want, "w").write("\n".join(first))
pick = lambda c: 'NR==FNR{w[$1]=1;next} FNR==1{for(i=1;i<=NF;i++)c[$i]=i;print;next} ' + c
with ThreadPoolExecutor(3) as ex:
    A = ex.submit(load, "userEnrollment", COL.format('$c["enrollmentState"] ~ /^api/')); B = ex.submit(load, "notes", pick('($c["tweetId"] in w)'), want)
    C = ex.submit(load, "noteStatusHistory", COL.format('$c["createdAtMillis"]>=1796774400000'))
    api = {r["participantId"] for r in A.result()[0]}; notes = {r["noteId"]: r for r in B.result()[0]}; st = {r["noteId"]: r["currentStatus"] for r in C.result()[0]}
end = max(int(r["createdAtMillis"]) for r in notes.values()) / 1000
want2 = tempfile.mktemp(); open(want2, "w").write("\n".join(notes))
R, _ = load("noteRatings", "NR==FNR{w[$1]=1;next} FNR==1||($1 in w)", want2, 12)
VAL = {"HELPFUL": 1, "SOMEWHAT_HELPFUL": .5, "NOT_HELPFUL": 0}; by, on = defaultdict(list), defaultdict(list)
for r in R:
    if r["helpfulnessLevel"] in VAL: by[r["noteId"]].append(VAL[r["helpfulnessLevel"]])
for i, r in notes.items():
    if r["noteAuthorParticipantId"] != own: on[r["tweetId"]].append(i)
P = [p for p in first if when(first[p]).timestamp() < end - 2 * 86400]; days = len({first[p]["ts"][:10] for p in P})
print(f"{len(P)} posts at least two days before the data ends, {days} days, {time.time() - T0:.0f} s; ours left out below")


def show(name, ps):
    n = len(ps)
    if not n: print(f"  {name:38} 0"); return
    m = {p: [i for i in on[p] if notes[i]["classification"] == MIS] for p in ps}
    v = [sum(x) / len(x) for p in ps if (x := [sum(by[i]) / len(by[i]) for i in m[p] if len(by[i]) >= 5])]
    b = sorted(sum(rnd.choices(v, k=len(v))) / len(v) for _ in range(500)) if v else [0] * 500; pc = lambda f: f"{100 * sum(bool(f(p)) for p in ps) / n:4.1f}%"
    print(f"  {name:38} {n:5} ({n / days:5.1f}/day) | someone wrote {pc(lambda p: m[p])} | Helpful {pc(lambda p: any(st.get(i) == H for i in m[p]))} | Not Helpful {pc(lambda p: any(st.get(i) == NH for i in m[p]))}"
          f" | none-needed note {pc(lambda p: any(notes[i]['classification'] != MIS for i in on[p]))} | rating {sum(v) / max(1, len(v)):.2f} ({b[12]:.2f}-{b[487]:.2f}, n={len(v)}) | under .5 {100 * sum(x < .5 for x in v) / max(1, len(v)):.0f}%")


show("all feed posts", P)
for a, b in ((0, 1), (1, 2), (2, 4), (4, 1e9)): show(f"requests at first sight {a:g}-{b:g}", [p for p in P if a - 1e-6 <= req(first[p]) < b - 1e-6])
for k in ("early", "requests", "reach", "fill"):
    q = [p for p in P if k in route[p]]; print(f"== route {k}"); show("all", q)
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 1e9)): show(f"requests then {a:g}-{b:g}", [p for p in q if a - 1e-6 <= route[p][k][0] < b - 1e-6])
    show("1M+ projected", [p for p in q if route[p][k][1]]); show("under 1M", [p for p in q if not route[p][k][1]])
half = sorted(first[p]["ts"] for p in P)[len(P) // 2]; print("== early, by half")
for nm, f in (("first half", lambda p: first[p]["ts"] < half), ("second half", lambda p: first[p]["ts"] >= half)):
    for lab, g in (("no request", lambda n: n < 1 - 1e-6), ("a request", lambda n: n >= 1 - 1e-6)): show(f"{nm}, {lab}", [p for p in P if "early" in route[p] and f(p) and g(route[p]["early"][0])])
base = {p for p in P if "early" in route[p] or "requests" in route[p] or "reach" in route[p]}
print("== whole rule, without fills"); show("today", list(base))
no0 = {p for p in base if "requests" in route[p] or "reach" in route[p] or route[p].get("early", (0,))[0] >= 1 - 1e-6}; show("early only with a request", list(no0))
nor = {p for p in no0 if "requests" in route[p] or route[p].get("early", (0,))[0] >= 1 - 1e-6}; show("and no reach route", list(nor))
show("dropped by the first change", list(base - no0)); show("dropped by the second", list(no0 - nor))
print(f"{time.time() - T0:.0f} s")
