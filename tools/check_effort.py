"""Do our notes fare worse when the model wrote them without searching? Our own log and note statuses, counts only.

    uv run tools/check_effort.py data/ledger.jsonl <our writer id>
"""
import json, os, re, subprocess, sys, tempfile
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]
from public_data import load

research, sent, ended = {}, [], []
for line in open(sys.argv[1]):
    if '"research_completed"' not in line and '"submitted"' not in line: continue
    try: r = json.loads(line)
    except ValueError: continue
    if r.get("test_mode") is True: continue
    if r.get("decision") == "research_completed":
        research[str(r["post_id"])] = r; ended.append(r)
    elif r.get("decision") == "submitted" and str(r["post_id"]) in research: sent.append((str(r["note_id"]), r, research[str(r["post_id"])]))
status, token = {}, ""
while True:
    raw = subprocess.run(["xurl", "/2/notes/search/notes_written?test_mode=false&max_results=100&note.fields=id,status" + (f"&pagination_token={token}" if token else "")], capture_output=True, text=True).stdout
    try: d = json.loads(raw)
    except ValueError: break
    status.update({n["id"]: n["status"].replace("currently_rated_", "") for n in d.get("data", [])}); token = (d.get("meta") or {}).get("next_token", "")
    if not token: break
want = tempfile.mktemp(); open(want, "w").write("\n".join(i for i, _, _ in sent))
by = defaultdict(list)
for r in load("noteRatings", "NR==FNR{w[$1]=1;next} FNR==1||($1 in w)", want, 8)[0]:
    v = {"HELPFUL": 1, "SOMEWHAT_HELPFUL": .5, "NOT_HELPFUL": 0}.get(r["helpfulnessLevel"])
    if v is not None: by[r["noteId"]].append(v)


def look(res):
    ds = [t["response"] for t in res.get("validation_trace") or [] if t.get("stage") == "draft"]
    if not ds or not any("_tool_trace" in x for x in ds): return None
    used = [q for x in ds for q in x.get("_tool_trace") or []]
    return sum(q["tool"] != "read_page" for q in used), sum(q["tool"] == "read_page" for q in used), ds


ABSENT = re.compile(r"\bno (?:\w+ ){0,3}(?:evidence|reports?|record|confirmation)\b|\bnot? (?:been )?(?:confirmed|reported)\b|\bunconfirmed\b|sem evid|no hay (?:evidencia|pruebas|registro)|aucune preuve|keine (?:Belege|Hinweise)", re.I)
G = defaultdict(list)
for i, s, res in sent:
    x = look(res)
    if not x or i not in status: continue
    n, reads, ds = x; r = by.get(i, []); row = (status[i], sum(r) / len(r) if len(r) >= 5 else None)
    G[f"searches {'0' if not n else '1' if n == 1 else '2-3' if n < 4 else '4+'}"].append(row); G["opened a page" if reads else "opened no page"].append(row)
    G["neither searched nor opened" if not n + reads else "searched or opened"].append(row)
    if ABSENT.search(s.get("note_text") or ""): G["says there is no evidence or report" + (", no search" if not n else ", searched")].append(row)
    G["all"].append(row)
for g, v in sorted(G.items()):
    m = [a for _, a in v if a is not None]
    print(f"{g:52} {len(v):3} notes  Helpful {sum(s == 'helpful' for s, _ in v)}  Not Helpful {sum(s == 'not_helpful' for s, _ in v)}  rated 5+ times {len(m)}: mean {sum(m) / max(1, len(m)):.2f}, under .5 {sum(a < .5 for a in m)}")
E2 = [look(r) for r in ended]; E2 = [x for x in E2 if x]
print("research runs", len(E2), "without a search", sum(not x[0] for x in E2), "of which wrote", sum(not x[0] and x[2][0].get("decision") == "WRITE NOTE" for x in E2))
