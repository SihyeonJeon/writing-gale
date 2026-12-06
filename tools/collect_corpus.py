"""
Build a study corpus: posts that got Community Notes, with every note written on them and how each
note ended up (helpful / not helpful / needs more ratings).

Notes and their outcomes come from X's public Community Notes data (already downloaded by
tools/build_benchmark.py or by hand). The public data has no post text, so the posts themselves, the
post they reply to and the post they quote are read through the official X API (GET /2/tweets, 100 ids
per request). Nothing is scraped.

Posts are picked where a helpful note exists, most-noted posts first: a post with several notes shows a
helpful note next to the ones that did not make it, on the same subject.

Output goes outside the repository (post text is other people's content and is not published here):
  <out>/posts.jsonl   one line per post: the API object plus the posts it refers to, media and author
  <out>/notes.jsonl   one line per note on those posts: text, tags, status, timing

  uv run tools/collect_corpus.py --dump ~/writing-gale-data/raw/2026-11-28 --limit 500

Re-running continues where it stopped. Each post read may be billed by X; --limit bounds one run.
"""

import argparse
import csv
import io
import json
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, List

csv.field_size_limit(10**9)

TWEET_FIELDS = "author_id,attachments,created_at,conversation_id,referenced_tweets,lang,note_tweet,public_metrics,possibly_sensitive,entities"
EXPANSIONS = "author_id,attachments.media_keys,referenced_tweets.id,referenced_tweets.id.author_id,referenced_tweets.id.attachments.media_keys"
MEDIA_FIELDS = "type,url,preview_image_url,alt_text,duration_ms"
USER_FIELDS = "username,name,verified,verified_type,public_metrics"
# X bills each returned object: a post $0.005, a user $0.010, a media item $0.005 (console, 2026-12-06).
# The default asks for posts only (the post, what it replies to, what it quotes); `attachments` still
# says whether a post has media. --with-authors-media adds the rest at about 4x the cost.
LEAN_EXPANSIONS = "referenced_tweets.id"
HELPFUL = "CURRENTLY_RATED_HELPFUL"
NOTE_FLAGS = [
    "misleadingFactualError", "misleadingManipulatedMedia", "misleadingOutdatedInformation",
    "misleadingMissingImportantContext", "misleadingUnverifiedClaimAsFact", "misleadingSatire", "misleadingOther",
]


def rows(zip_path: Path) -> Iterator[Dict[str, str]]:
    with zipfile.ZipFile(zip_path) as z, z.open(z.namelist()[0]) as f:
        yield from csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE)


def load_notes(dump: Path, days: int) -> Dict[str, List[Dict]]:
    """post id -> its notes (with status), for notes written in the last `days` days of the dump."""
    status = {r["noteId"]: r for r in rows(dump / "noteStatusHistory-00000.zip")}
    newest = max(int(r["createdAtMillis"]) for r in status.values())
    since = newest - days * 86_400_000
    by_post: Dict[str, List[Dict]] = defaultdict(list)
    for r in rows(dump / "notes-00000.zip"):
        if int(r["createdAtMillis"]) < since:
            continue
        s = status.get(r["noteId"], {})
        by_post[r["tweetId"]].append({
            "note_id": r["noteId"],
            "post_id": r["tweetId"],
            "author": r["noteAuthorParticipantId"],
            "created_ms": int(r["createdAtMillis"]),
            "classification": r["classification"],
            "tags": [k for k in NOTE_FLAGS if r.get(k) == "1"],
            "media_note": r.get("isMediaNote") == "1",
            "text": r["summary"],
            "status": s.get("currentStatus", ""),
            "first_status": s.get("firstNonNMRStatus", ""),
            "first_status_ms": int(s.get("timestampMillisOfFirstNonNMRStatus") or 0) or None,
            "locked_status": s.get("lockedStatus", ""),
        })
    return by_post


def fetch(ids: List[str], rich: bool = False) -> Dict:
    path = f"/2/tweets?ids={','.join(ids)}&tweet.fields={TWEET_FIELDS}"
    if rich:
        path += f"&expansions={EXPANSIONS}&media.fields={MEDIA_FIELDS}&user.fields={USER_FIELDS}"
    else:
        path += f"&expansions={LEAN_EXPANSIONS}"
    out = subprocess.run(["xurl", path], capture_output=True, text=True, timeout=60)
    try:
        return json.loads(out.stdout)
    except json.JSONDecodeError:
        raise RuntimeError((out.stdout + out.stderr)[:400])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dump", type=Path, required=True, help="Folder with notes-00000.zip and noteStatusHistory-00000.zip")
    ap.add_argument("--out", type=Path, default=Path.home() / "writing-gale-data" / "corpus")
    ap.add_argument("--days", type=int, default=120, help="Only notes from the last N days of the dump")
    ap.add_argument("--limit", type=int, default=500, help="Posts to request in this run")
    ap.add_argument("--min-notes", type=int, default=1, help="Only posts with at least this many notes")
    ap.add_argument("--english", action="store_true", help="Only posts whose helpful note is in English")
    ap.add_argument("--contrast", action="store_true", help="Only posts that also have a note that is not rated helpful")
    ap.add_argument("--recent-days", type=int, default=0, help="Only posts whose helpful note is from the last N days of the dump")
    ap.add_argument("--with-authors-media", action="store_true", help="Also read author and media objects (billed separately)")
    args = ap.parse_args()

    by_post = load_notes(args.dump, args.days)
    newest = max(n["created_ms"] for ns in by_post.values() for n in ns)

    def keep(ns: List[Dict]) -> bool:
        helpful = [n for n in ns if n["status"] == HELPFUL]
        if len(ns) < args.min_notes or not helpful:
            return False
        # Rough language test (share of ASCII characters); other Latin-script languages can slip through.
        if args.english and not any(sum(ch.isascii() for ch in n["text"]) > 0.95 * len(n["text"]) for n in helpful):
            return False
        if args.contrast and all(n["status"] == HELPFUL for n in ns):
            return False
        if args.recent_days and max(n["created_ms"] for n in helpful) < newest - args.recent_days * 86_400_000:
            return False
        return True

    wanted = [(pid, ns) for pid, ns in by_post.items() if keep(ns)]
    wanted.sort(key=lambda t: len(t[1]), reverse=True)
    print(f"{len(by_post)} noted posts in the last {args.days} days, {len(wanted)} selected")

    args.out.mkdir(parents=True, exist_ok=True)
    posts_path, notes_path, tried_path = args.out / "posts.jsonl", args.out / "notes.jsonl", args.out / "tried.txt"
    tried = set(tried_path.read_text().split()) if tried_path.exists() else set()
    todo = [pid for pid, _ in wanted if pid not in tried][: args.limit]
    got = 0
    with posts_path.open("a") as pf, notes_path.open("a") as nf, tried_path.open("a") as tf:
        for i in range(0, len(todo), 100):
            batch = todo[i : i + 100]
            try:
                resp = fetch(batch, args.with_authors_media)
            except (RuntimeError, subprocess.SubprocessError) as e:
                sys.exit(f"stopped after {got} posts: {e}")
            if "data" not in resp and "errors" not in resp:
                sys.exit(f"stopped after {got} posts: {json.dumps(resp)[:400]}")
            inc = resp.get("includes") or {}
            tweets = {t["id"]: t for t in inc.get("tweets", [])}
            users = {u["id"]: u for u in inc.get("users", [])}
            media = {m["media_key"]: m for m in inc.get("media", [])}

            def full(t: Dict) -> Dict:
                keys = (t.get("attachments") or {}).get("media_keys", [])
                return {**t, "author": users.get(t.get("author_id")), "media": [media[k] for k in keys if k in media]}

            for t in resp.get("data", []):
                refs = [
                    {"type": r["type"], **full(tweets[r["id"]])}
                    for r in t.get("referenced_tweets", []) if r["id"] in tweets
                ]
                pf.write(json.dumps({**full(t), "referenced": refs}, ensure_ascii=False) + "\n")
                for n in by_post[t["id"]]:
                    nf.write(json.dumps(n, ensure_ascii=False) + "\n")
                got += 1
            tf.write("\n".join(batch) + "\n")  # deleted or protected posts are not asked for again
            print(f"  {i + len(batch)}/{len(todo)} requested, {got} posts received")
            time.sleep(1.2)
    print(f"Done: {got} posts added to {posts_path}")


if __name__ == "__main__":
    main()
