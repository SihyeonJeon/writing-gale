"""
Turn the corpus from tools/collect_corpus.py into fine-tuning files (chat-format JSONL).

Two tasks, both split by post so no post is in both train and validation:

  write_*.jsonl   post (+ the post it quotes or replies to) and the source links  ->  the helpful note
                  The links the note cites are given as input: the model learns how a helpful note is
                  worded around sources it is handed, not to recall facts or invent links.
  judge_*.jsonl   post + a note  ->  "helpful" or "not helpful"
                  From posts that have both kinds of note. Notes still waiting for ratings are left out.

  uv run tools/build_training_set.py            # reads and writes under ~/writing-gale-data

Also writes ids.csv (post id, note id, task, split): the list to publish instead of post text.
"""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

HELPFUL = "CURRENTLY_RATED_HELPFUL"
NOT_HELPFUL = "CURRENTLY_RATED_NOT_HELPFUL"
URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")

WRITE_SYSTEM = (
    "You write a Community Note for a post on X. Use only the sources given. State what the sources "
    "state, make one point, and end with the source links."
)
JUDGE_SYSTEM = "Decide whether people with different viewpoints would rate this Community Note on the post as helpful. Answer 'helpful' or 'not helpful'."


def post_text(p: Dict) -> str:
    """Full text with shortened links replaced by where they point."""
    text = (p.get("note_tweet") or {}).get("text") or p.get("text") or ""
    for u in ((p.get("note_tweet") or {}).get("entities") or p.get("entities") or {}).get("urls", []):
        if u.get("url") and (u.get("unwound_url") or u.get("expanded_url")):
            text = text.replace(u["url"], u.get("unwound_url") or u["expanded_url"])
    return text.strip()


def describe(p: Dict) -> str:
    out = f"Post ({p.get('created_at', '')[:10]}):\n{post_text(p)}"
    if (p.get("attachments") or {}).get("media_keys") or p.get("media"):
        out += "\n[The post has an image or video.]"
    for r in p.get("referenced", []):
        label = "Quoted post" if r.get("type") == "quoted" else "In reply to"
        out += f"\n\n{label}:\n{post_text(r)}"
    return out


def split_of(post_id: str, val_share: float) -> str:
    h = int(hashlib.sha1(post_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < val_share else "train"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    root = Path.home() / "writing-gale-data"
    ap.add_argument("--corpus", type=Path, default=root / "corpus")
    ap.add_argument("--out", type=Path, default=root / "training")
    ap.add_argument("--lang", default="en", help="Post language to keep ('' = all)")
    ap.add_argument("--val-share", type=float, default=0.05)
    args = ap.parse_args()

    posts = {}
    for line in (args.corpus / "posts.jsonl").open():
        p = json.loads(line)
        posts[p["id"]] = p
    notes: Dict[str, List[Dict]] = defaultdict(list)
    seen = set()
    for line in (args.corpus / "notes.jsonl").open():
        n = json.loads(line)
        if n["note_id"] not in seen:
            seen.add(n["note_id"])
            notes[n["post_id"]].append(n)

    args.out.mkdir(parents=True, exist_ok=True)
    files = {f"{t}_{s}": (args.out / f"{t}_{s}.jsonl").open("w") for t in ("write", "judge") for s in ("train", "val")}
    ids = csv.writer((args.out / "ids.csv").open("w", newline=""))
    ids.writerow(["post_id", "note_id", "task", "split"])
    counts: Counter = Counter()
    for pid, p in posts.items():
        if args.lang and p.get("lang") != args.lang:
            continue
        split = split_of(pid, args.val_share)
        desc = describe(p)
        mine = notes[pid]
        for n in mine:
            text = " ".join(n["text"].split()) if "\n" not in n["text"] else n["text"].strip()
            urls = list(dict.fromkeys(u.rstrip(".,;") for u in URL_RE.findall(text)))
            if n["status"] == HELPFUL and urls and len(text) >= 40:
                user = desc + "\n\nSources:\n" + "\n".join(urls)
                rec = {"messages": [
                    {"role": "system", "content": WRITE_SYSTEM},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": text},
                ]}
                files[f"write_{split}"].write(json.dumps(rec, ensure_ascii=False) + "\n")
                ids.writerow([pid, n["note_id"], "write", split])
                counts[f"write_{split}"] += 1
        labelled = [n for n in mine if n["status"] in (HELPFUL, NOT_HELPFUL)]
        if len({n["status"] for n in labelled}) == 2:
            for n in labelled:
                rec = {"messages": [
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": desc + "\n\nNote:\n" + n["text"].strip()},
                    {"role": "assistant", "content": "helpful" if n["status"] == HELPFUL else "not helpful"},
                ]}
                files[f"judge_{split}"].write(json.dumps(rec, ensure_ascii=False) + "\n")
                ids.writerow([pid, n["note_id"], "judge", split])
                counts[f"judge_{split}_{'pos' if n['status'] == HELPFUL else 'neg'}"] += 1
    for f in files.values():
        f.close()
    print(dict(counts))
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
