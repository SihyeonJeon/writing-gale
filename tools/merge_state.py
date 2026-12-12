"""Merge an earlier saved state into the current one: python3 tools/merge_state.py <current_dir> <earlier_dir>.
Ledger lines from both are kept once each, in time order, in <earlier_dir>; every other file of the
current state replaces the earlier copy."""
import json
import shutil
import sys
from pathlib import Path

now, old = Path(sys.argv[1]), Path(sys.argv[2])
lines = {}
for src in (old / "ledger.jsonl", now / "ledger.jsonl"):
    if src.exists():
        for line in src.read_text().splitlines():
            if line.strip():
                lines.setdefault(line, None)


def ts(line: str) -> str:
    try:
        return json.loads(line).get("ts", "")
    except ValueError:
        return ""


merged = sorted(lines, key=ts)
for f in now.rglob("*"):
    if f.is_file() and f.name != "ledger.jsonl":
        target = old / f.relative_to(now)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
(old / "ledger.jsonl").write_text("\n".join(merged) + "\n")
print(f"ledger: {len(merged)} records after the merge")
