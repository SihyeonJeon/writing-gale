"""How much of the evidence behind our submitted notes was never compared with its page. Aggregates only, no text.

The quote check passes an item when the page cannot be read. This counts those items, whether every link in a note was
like that, and how such notes stand. With post ids, writes those posts' research records to a file for reading locally.

    uv run tools/check_unread_evidence.py data/ledger.jsonl [out.json post_id ...]
"""
import json, os, re, subprocess, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from note_writer.gates import _host, extract_urls
from note_writer.support import UNREADABLE_HOSTS, evidence_quote_problems, page_text

out, wanted = (sys.argv[2], set(sys.argv[3:])) if len(sys.argv) > 3 else (None, set())
research, sent, picked = {}, [], []
for line in open(sys.argv[1]):
    if '"feed_observed"' in line or '"seen"' in line: continue
    try: r = json.loads(line)
    except json.JSONDecodeError: continue
    if r.get("test_mode") is True: continue
    if str(r.get("post_id")) in wanted: picked.append(r)
    if r.get("decision") == "research_completed": research[r["post_id"]] = r
    elif r.get("decision") == "submitted" and r["post_id"] in research: sent.append((r, research[r["post_id"]]))
if out: json.dump(picked, open(out, "w"), ensure_ascii=False)

status, token = {}, ""
while True:
    raw = subprocess.run(["xurl", "/2/notes/search/notes_written?test_mode=false&max_results=100&note.fields=id,status" + (f"&pagination_token={token}" if token else "")], capture_output=True, text=True).stdout
    try: d = json.loads(raw[: raw.rfind("}") + 1])
    except json.JSONDecodeError: break
    status.update({n["id"]: n["status"].replace("currently_rated_", "") for n in d.get("data", [])}); token = (d.get("meta") or {}).get("next_token", "")
    if not token: break

def kind(e):
    u = e.get("url", "")
    if _host(u) in UNREADABLE_HOSTS: return "site never opened"
    t = page_text(u)
    if not t or len(t) < 500: return "page unreadable now"
    return "quote not on page now" if evidence_quote_problems([e], {u: t}) else "quote on page"

notes = []
for s, r in sent:
    drafts = [t["response"] for t in r.get("validation_trace") or [] if t["stage"] == "draft"]
    if drafts: notes.append((s, drafts[-1]))
items = [(i, e) for i, (_, d) in enumerate(notes) for e in d.get("evidence", [])]
with ThreadPoolExecutor(16) as ex: kinds = list(ex.map(lambda x: kind(x[1]), items))
per = defaultdict(list)
for (i, _), k in zip(items, kinds): per[i].append(k)
print(f"submitted notes with a trace: {len(notes)}; evidence items {len(items)}: {dict(Counter(kinds).most_common())}")
print("sites never opened, by site:", Counter(_host(e["url"]) for (_, e), k in zip(items, kinds) if k == "site never opened").most_common())
print("pages unreadable now, by site:", Counter(_host(e["url"]) for (_, e), k in zip(items, kinds) if k == "page unreadable now").most_common(15))
UN = {"site never opened", "page unreadable now"}
table = defaultdict(Counter)
for i, (s, d) in enumerate(notes):
    ks = per[i]; st = status.get(str(s.get("note_id")), "not listed")
    table["none unread" if not UN & set(ks) else "all unread" if set(ks) <= UN else "some unread"][st] += 1
    urls = extract_urls(d["note_text"]); hosts = {_host(u) for u in urls}
    table["links: every one a video/social site" if hosts <= UNREADABLE_HOSTS else "links: some video/social" if hosts & UNREADABLE_HOSTS else "links: no video/social"][st] += 1
    table["says no evidence/report exists" if re.search(r"\bno (?:\w+ ){0,3}(?:evidence|reports?|records?|statement|source)\b", d["note_text"], re.I) else "does not say so"][st] += 1
    table["has assumptions" if d.get("assumptions") else "no assumptions"][st] += 1
for k, c in table.items(): print(f"  {k}: {sum(c.values())} {dict(c)}")
