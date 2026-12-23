"""Why researched posts end without a note. Aggregates only, no text.

Counts how each research ended, which checks failed in each round and whether the repair passed, then reopens the
pages whose quotation was called absent and measures how close the page's words are.

    uv run tools/check_gates.py data/ledger.jsonl [days]
"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from note_writer.gates import _host
from note_writer.support import UNREADABLE_HOSTS, _quote_normalized, page_text

since = datetime.now(timezone.utc) - timedelta(days=float(sys.argv[2]) if len(sys.argv) > 2 else 7)
KIND = (("quote absent", "evidence quote is absent"), ("quote missing", "missing supporting source quote"), ("no evidence", "evidence ledger is empty"), ("one site", "rests on one site"),
        ("names/numbers", "names/numbers in the note"), ("evaluator", "ClaimOpinion evaluator"), ("image", "image"), ("no tags", "no misleading_tags"))
kind = lambda p: next((k for k, s in KIND if s in p), "other: " + re.sub(r"https?://\S+", "URL", p)[:60])
runs, ends = [], Counter()
for line in open(sys.argv[1]):
    try:
        r = json.loads(line)
        if datetime.fromisoformat(r["ts"]) < since or r.get("test_mode") is not False:
            continue
    except (json.JSONDecodeError, KeyError, ValueError):
        continue
    if r["decision"] == "research_completed":
        runs.append(r)
    elif r["decision"] not in ("seen", "feed_observed", "run_summary", "qualified"):
        ends["full" if "number of AI API notes" in str(r.get("error")) else r["decision"]] += 1
print(f"since {since:%m-%d}: {len(runs)} researched with a trace; ends: {dict(ends.most_common())}")

path, failed, absent = Counter(), defaultdict(Counter), []
for r in runs:
    drafts = {t["round"]: t["response"] for t in r["validation_trace"] if t["stage"] == "draft"}
    gates = {t["round"]: t["problems"] for t in r["validation_trace"] if t["stage"] == "gates"}
    if not drafts:
        path["no draft"] += 1; continue
    last = max(drafts); wrote = drafts[0]["decision"] == "WRITE NOTE"
    if not wrote:
        path["first answer declines"] += 1; continue
    passed = not gates.get(last, ["x"]) and drafts[last]["decision"] == "WRITE NOTE"
    end = "passed at once" if passed and last == 0 else "passed after repair" if passed else "repair declines" if drafts[last]["decision"] != "WRITE NOTE" else "repair fails a check"
    path[end] += 1
    for k in {kind(p) for p in gates.get(0, [])}:
        failed["round 0: " + k][end] += 1
    if last and end == "repair fails a check":
        for k in {kind(p) for p in gates.get(last, [])}:
            failed["last round: " + k][end] += 1
    only = {kind(p) for p in gates.get(last, [])} == {"quote absent"}
    for n, ps in gates.items():
        for p in ps:
            if (m := re.search(r"evidence quote is absent from (.*?); open", p)):
                absent += [(n, e.get("quote", ""), m[1], end, only and n == last, m[1] in drafts[n]["note_text"]) for e in drafts[n].get("evidence", []) if e.get("url") == m[1]]
print("how research went:", dict(path.most_common()))
for k in sorted(failed):
    print(f"  {k}: {sum(failed[k].values())} -> {dict(failed[k].most_common())}")


def closeness(item):
    _, quote, url, *_ = item
    text = None if _host(url) in UNREADABLE_HOSTS else page_text(url)
    if not text or len(text) < 500:
        return "page unreadable now", 0.0
    t = _quote_normalized(text); parts = [q for q in (_quote_normalized(x) for x in re.split(r"\.{3,}|…", quote)) if len(q) >= 12] or [_quote_normalized(quote)]
    worst = 1.0
    for q in parts:
        if q in t:
            continue
        flat = lambda s: re.sub(r"[^\w]+", " ", s).strip()
        if flat(q) in flat(t):
            worst = min(worst, .99); continue
        qw, tw = flat(q).split(), flat(t).split(); n = len(qw); idx = defaultdict(list)
        for i, w in enumerate(tw):
            idx[w].append(i)
        starts = Counter(max(0, i - j) for j, w in enumerate(qw) if len(idx[w]) < 60 for i in idx[w])
        best = max((SequenceMatcher(None, qw, tw[s:s + n + 3], autojunk=False) for s, _ in starts.most_common(12)), key=lambda m: sum(b.size for b in m.get_matching_blocks()), default=None)
        worst = min(worst, sum(b.size for b in best.get_matching_blocks()) / n if best and n else 0.0)
    return ("exact now" if worst == 1 else "only punctuation differs" if worst >= .99 else "90%+ of words in order" if worst >= .9 else "70-90%" if worst >= .7 else "40-70%" if worst >= .4 else "under 40%"), worst


with ThreadPoolExecutor(12) as ex:
    res = list(ex.map(closeness, absent))
print(f"quotes called absent: {len(absent)}")
for lab, sel in (("all", lambda a: True), ("the only failure in the last round", lambda a: a[4]), ("page is cited in the note", lambda a: a[5]), ("page is not cited in the note", lambda a: not a[5])):
    c = Counter(x[0] for a, x in zip(absent, res) if sel(a)); print(f"  {lab}: {dict(c.most_common())}")
print("  sites:", Counter(_host(a[2]) for a in absent).most_common(12))
