"""How do notes fare that rest on nothing having been found ("no evidence", "no credible reports confirm")? Aggregates only.

English and other notes since START, settled three days: Helpful and Not Helpful per hundred, for notes that open with the
absence, notes that mention it later, and the rest; for API writers and people; and on the same post.

    python tools/check_absence_notes.py
"""
import csv, io, re, sys, tempfile, time, urllib.request, zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

csv.field_size_limit(10**9); T0 = time.time()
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
THING = r"(?:\w+[ -]){0,4}(?:evidence|reports?|records?|sources?|proof|statement|announcement|outlets?|confirmation|indication)"
ABS = re.compile(r"\b(?:there (?:is|are|has been|have been) )?no " + THING + r"\b|\bnot (?:been )?(?:verified|confirmed|corroborated)\b|\bunverified\b|\bno hay (?:\w+ ){0,2}(?:evidencia|pruebas|registros?|reportes)\b|\bnão há (?:\w+ ){0,2}(?:evidências?|provas|registros?)\b", re.I)
def group(r):
    body = re.sub(r"\s+", " ", URL.sub("", r["summary"])).strip()
    if not (m := ABS.search(body)): return "no such wording"
    rest = body[:m.start()] + re.split(r"(?<=[.!?])\s", body[m.start():], maxsplit=1)[-1] if re.search(r"[.!?]\s", body[m.start():]) else body[:m.start()]
    # Something concrete beside the absence: a figure, a quotation or what the picture or story really is.
    solid = re.search(r"\d|[\"“”]|\b(?:actually|instead|originally|is from|was taken|shows|real(?:ly)?)\b", rest, re.I)
    return ("opens with it" if m.start() < 25 else "says it later") + (", with a figure, quotation or origin" if solid else ", nothing else concrete")
settled = [r for r in notes if int(r["createdAtMillis"]) < last - 3 * 86400000]
G = {r["noteId"]: group(r) for r in settled}
def show(title, rs):
    c = defaultdict(Counter)
    for r in rs: c[G[r["noteId"]]][st.get(r["noteId"], "")] += 1
    print("==", title)
    for k in sorted(c): n = sum(c[k].values()); print(f"  {k:<58} {n:>7} notes  Helpful {100 * c[k][H] / n:5.1f}%  Not Helpful {100 * c[k][NH] / n:5.1f}%")
show("API writers", [r for r in settled if r["noteAuthorParticipantId"] in api]); show("people", [r for r in settled if r["noteAuthorParticipantId"] not in api])
ok = {r["noteId"] for r in settled}; c = defaultdict(Counter)
for v in by.values():
    v = [r for r in v if r["noteId"] in ok and r["noteAuthorParticipantId"] in api]
    if len({G[r["noteId"]] == "no such wording" for r in v}) == 2:
        for r in v: c["absence" if G[r["noteId"]] != "no such wording" else "other"][st.get(r["noteId"], "")] += 1
print("== API notes on posts that got both kinds")
for k, x in c.items(): n = sum(x.values()); print(f"  {k}: {n} notes  Helpful {100 * x[H] / n:.1f}%  Not Helpful {100 * x[NH] / n:.1f}%")
print(f"{time.time() - T0:.0f} s")
