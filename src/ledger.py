"""
Append-only JSONL ledger of every post the writer has looked at.

- Skips posts already handled (one note per post; avoids paying the LLM twice for the same post).
- Keeps decisions, gate problems and note text so later runs can be analysed against
  evaluator scores / CRH outcomes.

Location: data/ledger.jsonl (gitignored). Override with LEDGER_PATH.
"""

import json
import os
import re
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Set

_lock = threading.Lock()

# Decisions that mean "don't look at this post again". Errors are retried on later runs.
FINAL_DECISIONS = {"prefilter_skip", "evaluator_skip", "critic_skip", "submitted", "duplicate", "post_full", "NO NOTE NEEDED", "NOT ENOUGH EVIDENCE", "gate_failed", "dry_run"}


# The ledger grows by about 100 MB a week and a pass asks it a dozen questions. Records are kept in memory and only lines
# added since the last question are read. What no question here needs stays on disk only: research traces, and repeat
# feed observations older than KEEP_OBSERVED_H (1.7 million of them by Dec 23, 1.8 of the ledger's 1.83 GB).
KEEP_OBSERVED_H = 26
_read_lock = threading.Lock()
_cache: Dict[str, Any] = {"path": None, "inode": None, "offset": 0, "records": [], "times": []}


def _parse(line: bytes) -> tuple | None:
    try:
        rec = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(rec, dict):
        return None
    rec.pop("validation_trace", None)
    try:
        t = datetime.fromisoformat(rec["ts"]).timestamp()
    except (KeyError, ValueError, TypeError):
        t = None
    return rec, t


def _load() -> tuple:
    """(records, their times) of the whole ledger, in file order."""
    path = ledger_path()
    if not path.exists():
        return [], []
    with _read_lock:
        stat = path.stat()
        if (_cache["path"], _cache["inode"]) != (str(path), stat.st_ino) or stat.st_size < _cache["offset"]:
            _cache.update(path=str(path), inode=stat.st_ino, offset=0, records=[], times=[])
        tail = b""
        if stat.st_size > _cache["offset"]:
            with path.open("rb") as f:
                f.seek(_cache["offset"])
                old = (datetime.now(timezone.utc) - timedelta(hours=KEEP_OBSERVED_H)).isoformat().encode()
                for line in f:
                    if not line.endswith(b"\n"):  # still being written, or a file without a last line break
                        tail = line
                        break
                    _cache["offset"] += len(line)
                    # Told apart without parsing: record() writes the time first and the decision third.
                    if line.startswith(b'{"ts": "') and b'"decision": "feed_observed"' in line[:120] and line[8:8 + len(old)] < old:
                        continue
                    if got := _parse(line):
                        _cache["records"].append(got[0])
                        _cache["times"].append(got[1])
        records, times = list(_cache["records"]), list(_cache["times"])
    if tail and (got := _parse(tail)):
        records.append(got[0])
        times.append(got[1])
    return records, times


def ledger_path() -> Path:
    return Path(os.getenv("LEDGER_PATH", Path(__file__).resolve().parent.parent / "data" / "ledger.jsonl"))


def handled_post_ids(include_dry_run: bool = False) -> Set[str]:
    done: Set[str] = set()
    for rec in _load()[0]:
        decision = rec.get("decision")
        if decision == "dry_run" and not include_dry_run:
            continue
        if decision == "evaluator_skip" and rec.get("test_mode", True):
            score = re.search(r"scored this note (-?\d+(?:\.\d+)?)", rec.get("error", ""))
            minimum = max(-1.9, min(0.0, float(os.getenv("TEST_CLAIM_MIN_SCORE") or 0)))
            if score and minimum < 0 and float(score[1]) >= minimum:
                continue
        if decision in FINAL_DECISIONS:
            done.add(str(rec.get("post_id")))
    return done


def record(post_id: str, decision: str, **fields: Any) -> None:
    rec: Dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "post_id": str(post_id),
        "decision": decision,
        **fields,
    }
    path = ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, path.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def records_since(hours: float = 24) -> List[Dict[str, Any]]:
    since = datetime.now(timezone.utc).timestamp() - hours * 3600
    return [rec for rec, t in zip(*_load()) if t is not None and t >= since]


def submitted_last_24h(test_mode: bool) -> int:
    """Notes submitted in the last 24 hours in this mode (for the daily cap)."""
    return sum(
        1 for r in records_since(24)
        if r.get("decision") == "submitted" and bool(r.get("test_mode", True)) == test_mode
    )


def submitted_last_hours(hours: float, test_mode: bool) -> int:
    """Notes submitted in the last `hours` in this mode (for spreading the daily cap over the day)."""
    return sum(
        1 for r in records_since(hours)
        if r.get("decision") == "submitted" and bool(r.get("test_mode", True)) == test_mode
    )


def usd_last_24h() -> float:
    """xAI spend over the last 24 hours, from the per-run summaries."""
    return sum(float(r.get("llm_usd") or 0) for r in records_since(24) if r.get("decision") == "run_summary")


def usd_last_hours(hours: float) -> float:
    """xAI spend over the last `hours`, from the per-run summaries."""
    return sum(float(r.get("llm_usd") or 0) for r in records_since(hours) if r.get("decision") == "run_summary")


def last_research_run() -> datetime | None:
    """When a run last researched at least one post."""
    times = [r["ts"] for r in records_since(48) if r.get("decision") == "run_summary" and r.get("processed")]
    return datetime.fromisoformat(max(times)) if times else None


def first_seen() -> Dict[str, datetime]:
    """When each post first showed up in our feed (the time of its `seen` record)."""
    out: Dict[str, datetime] = {}
    for rec in all_records():
        if rec.get("decision") == "seen":
            try:
                out.setdefault(str(rec.get("post_id")), datetime.fromisoformat(rec["ts"]))
            except (KeyError, ValueError):
                continue
    return out


def first_seen_requests() -> Dict[str, tuple]:
    """For each post: (time of its first `seen` record, note requests at that moment)."""
    out: Dict[str, tuple] = {}
    for rec in all_records():
        if rec.get("decision") == "seen" and str(rec.get("post_id")) not in out:
            try:
                out[str(rec["post_id"])] = (datetime.fromisoformat(rec["ts"]), 2 ** float(rec.get("demand") or 0) - 1)
            except (KeyError, ValueError, TypeError):
                continue
    return out


def first_seen_records() -> Dict[str, Dict[str, Any]]:
    """Each post's first `seen` record, with its counters at that moment."""
    out: Dict[str, Dict[str, Any]] = {}
    for rec in all_records():
        if rec.get("decision") == "seen":
            out.setdefault(str(rec.get("post_id")), rec)
    return out


def latest_feed_observations(now: datetime | None = None) -> Dict[str, Dict[str, Any]]:
    """Latest usable prior metric snapshot for each candidate, at least a minute apart."""
    now = now or datetime.now(timezone.utc)
    out = {}
    for rec in records_since(1):
        if rec.get("decision") not in {"seen", "feed_observed"} or not rec.get("post_public_metrics"):
            continue
        try:
            elapsed = (now - datetime.fromisoformat(rec["ts"])).total_seconds()
            pid = str(rec["post_id"])
            if 60 <= elapsed <= 3600 and (pid not in out or rec["ts"] > out[pid]["ts"]):
                out[pid] = rec
        except (KeyError, ValueError, TypeError):
            continue
    return out


def seen_post_ids() -> Set[str]:
    return {str(rec.get("post_id")) for rec in _load()[0] if rec.get("decision") == "seen"}


def all_records() -> List[Dict[str, Any]]:
    """Every record but old repeat feed observations, without the research traces (read the file itself for those)."""
    return _load()[0]
