"""Do the pages our notes name as the source of a post's picture show that picture? Aggregates only, no text.

Splits the named pages by what the reverse image search said (whole image, part of it, not listed) and lets the vision
model compare the post's picture with the page's lead image, the comparison image_check runs on unlisted pages.

    uv run tools/check_image_sources.py data/ledger.jsonl
"""
import json, os, subprocess, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from note_writer.gates import _host, extract_urls
from note_writer.image_check import compare, is_official, lead_image

rows, sent, pages_seen = {}, {}, Counter()
for line in open(sys.argv[1]):
    if '"feed_observed"' in line or '"seen"' in line: continue
    try: r = json.loads(line)
    except json.JSONDecodeError: continue
    if r.get("test_mode") is True: continue
    p = r.get("post_id")
    if r.get("decision") == "submitted": sent[p] = str(r.get("note_id"))
    if r.get("decision") != "research_completed": continue
    tr = r.get("validation_trace") or []
    found = next((t.get("reverse_image_results") for t in tr if t["stage"] == "media_search_inputs"), None) or {}
    for g in found.get("pages", []): pages_seen["whole image" if g["full"] else "part of the image"] += 1
    for t in tr:
        d = t.get("response") if t["stage"] == "draft" else None
        if not d or d.get("decision") != "WRITE NOTE" or not d.get("image_source_url"): continue
        u = d["image_source_url"].rstrip("/")
        if u not in {x.rstrip("/") for x in extract_urls(d["note_text"])}: continue
        m = next((g for g in found.get("pages", []) if g["url"].rstrip("/") == u), None)
        rows[(p, u)] = {"post": p, "url": u, "match": "official" if is_official(u) else "not listed" if m is None else "whole image" if m["full"] else "part of the image"}
print("pages offered to the writer:", dict(pages_seen)); print("pages named as the picture's source:", dict(Counter(r["match"] for r in rows.values())))

def call(path):
    raw = subprocess.run(["xurl", path], capture_output=True, text=True).stdout
    try: return json.loads(raw[: raw.rfind("}") + 1])
    except json.JSONDecodeError: return {}
image, ids = {}, sorted({r["post"] for r in rows.values()})
for i in range(0, len(ids), 100):
    d = call("/2/tweets?ids=" + ",".join(ids[i:i + 100]) + "&expansions=attachments.media_keys&media.fields=url,preview_image_url,type")
    media = {m["media_key"]: m for m in (d.get("includes") or {}).get("media", [])}
    for t in d.get("data", []):
        for k in (t.get("attachments") or {}).get("media_keys", []):
            if (u := media.get(k, {}).get("url") or media.get(k, {}).get("preview_image_url")): image.setdefault(t["id"], u)
status = {n["id"]: n["status"].replace("currently_rated_", "") for n in call("/2/notes/search/notes_written?test_mode=false&max_results=100&note.fields=id,status").get("data", [])}

def look(r):
    if r["post"] not in image: return "post picture gone"
    page = lead_image(r["url"])
    if not page: return "page shows no lead image"
    try: return compare(image[r["post"]], page)[0]
    except Exception as e: return "failed " + type(e).__name__
rows = list(rows.values())
with ThreadPoolExecutor(8) as ex: seen = list(ex.map(look, rows))
table, stand = defaultdict(Counter), defaultdict(Counter)
for r, s in zip(rows, seen):
    table[r["match"]][s] += 1
    if r["post"] in sent: table[r["match"] + ", submitted"][s] += 1; stand[r["match"]][status.get(sent[r["post"]], "not listed")] += 1
for k in sorted(table): print(f"  {k}: {sum(table[k].values())} {dict(table[k].most_common())}")
print("standing of submitted notes:", {k: dict(v) for k, v in stand.items()})
print("submitted, part of the image or unlisted, seen as different:", [(sent[r["post"]], r["match"], _host(r["url"])) for r, s in zip(rows, seen) if s == "different" and r["post"] in sent])
