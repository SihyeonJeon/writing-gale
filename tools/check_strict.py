"""If only about two notes a day can go out, which moment in a post's first two hours is worth one? Our feed log and
public note statuses, counts only. The thresholds are read on days up to --split and judged on the days after it.

    uv run tools/check_strict.py data/ledger.jsonl <our writer id>
"""
import json, os, sys, tempfile, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "src")]
from public_data import COL, load
from selection import early_chance

PATH, own, T0 = sys.argv[1], sys.argv[2], time.time()
SPLIT = "2026-12-19"  # early_chance was fitted on days before this one
H, NH, MIS = "CURRENTLY_RATED_HELPFUL", "CURRENTLY_RATED_NOT_HELPFUL", "MISINFORMED_OR_POTENTIALLY_MISLEADING"
ts = lambda s: datetime.fromisoformat(s).timestamp()


def part(span):
    out, sent, tried = [], [], []
    with open(PATH, "rb") as f:
        if span[0]: f.seek(span[0] - 1); f.readline()
        while f.tell() < span[1] and (line := f.readline()):
            if b'"submitted"' in line:
                try: r = json.loads(line)
                except ValueError: continue
                if r.get("decision") == "submitted" and not r.get("test_mode", True): sent.append((str(r["post_id"]), str(r.get("note_id")), r["ts"]))
            if b'"research_completed"' in line:
                try: r = json.loads(line)
                except ValueError: continue
                if r.get("decision") == "research_completed" and r.get("test_mode") is not True: tried.append((str(r["post_id"]), r["ts"]))
            if b'"seen"' not in line and b'"feed_observed"' not in line: continue
            try: r = json.loads(line)
            except ValueError: continue
            if r.get("decision") not in ("seen", "feed_observed") or r["ts"] < "2026-12-09": continue
            out.append((r["post_id"], r["ts"], r["decision"] == "seen", 2 ** float(r.get("demand") or 0) - 1, float(r.get("views_24h") or 0), float(r.get("age_h") or 99), r.get("post_public_metrics") or {}))
    return out, sent, tried


if __name__ == "__main__":
    size, n = os.path.getsize(PATH), 32
    with Pool(os.cpu_count()) as pool: got = pool.map(part, [(size * i // n, size * (i + 1) // n) for i in range(n)], chunksize=1)
    log, sent, tried = defaultdict(dict), {}, {}
    for o, s, q in got:
        tried.update(q)
        for r in o: log[r[0]][r[1]] = r
        for p, i, t in s: sent[i] = (p, t)
    # one row per look at a post in its first two hours in the feed
    looks, most, begin = defaultdict(list), {}, {}
    for p, d in log.items():
        rows = [d[k] for k in sorted(d)]; f = rows[0]
        if not f[2]: continue
        begin[p] = ts(f[1]); most[p] = max(r[3] for r in rows)
        if f[5] >= 8: continue
        for r in rows:
            w = (ts(r[1]) - begin[p]) / 60
            if w > 120: break
            c = early_chance(r[6], r[3], {"ts": f[1], "age_h": f[5], "post_public_metrics": f[6]}, datetime.fromisoformat(r[1])) if w >= 4 else None
            looks[p].append({"w": w, "t": ts(r[1]), "n": r[3], "g": r[3] - f[3], "c": (c or 0.0) if w <= 45 else 0.0, "c2": c or 0.0, "v": 10 ** r[4], "ph": (r[3] - f[3]) / max(w / 60, .1)})
    print(f"{len(looks)} posts, {sum(map(len, looks.values()))} looks, {len(sent)} notes of ours, {time.time() - T0:.0f} s", flush=True)
    want = tempfile.mktemp(); open(want, "w").write("\n".join({*looks, *(p for p, _ in sent.values())}))
    with ThreadPoolExecutor(3) as ex:
        B = ex.submit(load, "notes", 'NR==FNR{w[$1]=1;next} FNR==1{for(i=1;i<=NF;i++)c[$i]=i;print;next} ($c["tweetId"] in w)', want)
        C = ex.submit(load, "noteStatusHistory", COL.format('$c["createdAtMillis"]>=1796774400000'))
        notes = {r["noteId"]: r for r in B.result()[0]}; st = {r["noteId"]: r["currentStatus"] for r in C.result()[0]}
    end = max(int(r["createdAtMillis"]) for r in notes.values()) / 1000
    on = defaultdict(list)
    for i, r in notes.items():
        if r["noteAuthorParticipantId"] != own and r["classification"] == MIS: on[r["tweetId"]].append(st.get(i))
    P = [p for p in looks if begin[p] < end - 2 * 86400]; day = lambda p: datetime.utcfromtimestamp(begin[p]).strftime("%Y-%m-%d")
    A, Z = [p for p in P if day(p) < SPLIT], [p for p in P if day(p) >= SPLIT]
    nd = {id(A): len({day(p) for p in A}), id(Z): len({day(p) for p in Z})}
    print(f"judged: {len(A)} posts in {nd[id(A)]} days before {SPLIT}, {len(Z)} in {nd[id(Z)]} days from it; {time.time() - T0:.0f} s\n")

    def cell(S, rule):
        hit = {}
        for p in S:
            x = next((x for x in looks[p] if rule(x)), None)
            if x: hit[p] = x
        k = len(hit); d = max(1, nd[id(S)])
        if not k: return "   0"
        h = sum(H in on[p] for p in hit); b = sum(NH in on[p] for p in hit); wr = sum(bool(on[p]) for p in hit); w = sorted(x["w"] for x in hit.values())[k // 2]
        grow = [p for p, x in hit.items() if x["n"] < 4]; later = sum(most[p] >= 4 for p in grow)
        return f"{k:4} ({k / d:4.1f}/day) Helpful {h:3} = {100 * h / k:3.0f}%  Not Helpful {b:2} = {100 * b / k:3.0f}%  someone wrote {100 * wr / k:3.0f}%  4+ requests later {later}/{len(grow)}  at {w:3.0f} min"

    rules = {"every post": lambda x: True}
    for c in (.3, .25, .2, .17, .14):
        rules[f"chance {c:g}+, up 1+, to 45 min"] = lambda x, c=c: x["c"] >= c and x["g"] > .99
        rules[f"chance {c:g}+, up 1+, to 120 min"] = lambda x, c=c: x["c2"] >= c and x["g"] > .99
    for c in (.4, .35, .3, .25, .2): rules[f"chance {c:g}+, a request, to 45 min"] = lambda x, c=c: x["c"] >= c and x["n"] > .99
    for c in (.4, .3): rules[f"chance {c:g}+, a request, to 120 min"] = lambda x, c=c: x["c2"] >= c and x["n"] > .99
    for c in (.5, .4, .3): rules[f"chance {c:g}+, no request needed, to 45 min"] = lambda x, c=c: x["c"] >= c
    for name, f in rules.items(): print(f"{name}\n   before {cell(A, f)}\n   after  {cell(Z, f)}")

    # Does it matter how long after first sight a post reaches the level for a place? By the minute it first does.
    born = defaultdict(list)
    for i, r in notes.items():
        if r["noteAuthorParticipantId"] != own and r["classification"] == MIS: born[r["tweetId"]].append((int(r["createdAtMillis"]) / 1000, st.get(i)))
    first = lambda p, c: next((x for x in looks[p] if x["c"] >= c and x["n"] > .99), None)
    for c in (.3, .25, .2):
        print(f"\nchance {c:g}+ with a request, by minute of first reaching it")
        for a, b in ((4, 6), (6, 10), (10, 15), (15, 25), (25, 46), (4, 15), (15, 46)):
            for name, S in (("before", A), ("after", Z), ("all", P)):
                if name != "all" and (a, b) not in ((4, 15), (15, 46)): continue
                hit = [(p, x) for p in S if (x := first(p, c)) and a <= x["w"] < b]; k = len(hit)
                if not k: continue
                h = sum(H in on[p] for p, _ in hit); bad = sum(NH in on[p] for p, _ in hit)
                ahead = sum(any(t < x["t"] for t, _ in born[p]) for p, x in hit); hb = sum(any(t < x["t"] and s == H for t, s in born[p]) for p, x in hit)
                print(f"   {a:2}-{b:2} min {name:6} {k:4} posts  Helpful {h:3} = {100 * h / k:3.0f}%  Not Helpful {bad:2}  a note already there {100 * ahead / k:3.0f}%  the Helpful one already there {hb}/{h}", flush=True)

    # How many places each rule would fill, day by day to the end of the log, and what became of our own notes that fit it.
    days = sorted({day(p) for p in looks})[-10:]
    print("\nposts a day (UTC)  " + " ".join(d[5:] for d in days))
    for name, f in list(rules.items())[1:]:
        fit = {p for p in looks if any(f(x) for x in looks[p])}
        mine = [st.get(i) or "?" for i, (p, t) in sent.items() if any(f(x) and x["t"] <= ts(t) for x in looks.get(p, []))]
        done = [p for p in fit if p in tried]
        print(f"{name:42}" + " ".join(f"{sum(day(p) == d for p in fit):5}" for d in days) + f" | our notes {len(mine)}: Helpful {mine.count(H)}, Not Helpful {mine.count(NH)} | researched {len(done)}, note sent {len(set(done) & {p for p, _ in sent.values()})}")
    print(f"{time.time() - T0:.0f} s")
