"""Reads the public Community Notes files, narrowed by awk before Python sees them."""
import csv, io, os, subprocess, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

csv.field_size_limit(10**9)
BASE = "https://ton.twimg.com/birdwatch-public-data/{d:%Y/%m/%d}/{kind}/{file}-{i:05d}.zip"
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
