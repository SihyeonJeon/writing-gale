"""Other writers' notes on given posts, with their status, from the public files. Texts go to a file, never to the log.

    uv run tools/check_post_notes.py <post ids, comma separated> <out.json>
"""
import json, os, sys, tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from public_data import COL, load

ids = [p for p in sys.argv[1].split(",") if p.strip().isdigit()]
want = tempfile.mktemp(); open(want, "w").write("\n".join(ids))
since = min(((int(p) >> 22) + 1288834974657) for p in ids)
with ThreadPoolExecutor(2) as ex:
    B = ex.submit(load, "notes", 'NR==FNR{w[$1]=1;next} FNR==1{for(i=1;i<=NF;i++)c[$i]=i;print;next} ($c["tweetId"] in w)', want)
    C = ex.submit(load, "noteStatusHistory", COL.format(f'$c["createdAtMillis"]>={since}'))
    notes, st = B.result()[0], {r["noteId"]: r["currentStatus"] for r in C.result()[0]}
print(f"newest status {max(st, key=int, default='-')}")
for p in ids: print(p, dict(Counter(st.get(r["noteId"], "no status yet") for r in notes if r["tweetId"] == p)))
json.dump([{**{k: r[k] for k in ("noteId", "tweetId", "createdAtMillis", "classification", "summary")}, "status": st.get(r["noteId"])} for r in notes], open(sys.argv[2], "w"))
