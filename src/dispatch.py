"""
When to start the model.

Reading the feed costs nothing, so it runs every few minutes. A self-hosted model costs money from the
moment its GPU starts, and each start pays for loading the weights again. So a run researches posts only
when waiting would cost more than starting:

  WAKE_SCORE         a waiting post scores at least this -> start now (a strong post should not wait)
  WAKE_QUEUE         at least this many posts are waiting -> start now (the start-up is shared)
  WAKE_MAX_WAIT_MIN  the longest-waiting post has waited this long -> start now

With none of them set, every run researches (the behaviour for a per-token API, which has no start-up
cost). A run that starts takes the whole queue, best first, up to its post limit.
"""

import os
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple


def _f(name: str) -> float:
    return float(os.getenv(name) or 0)


def should_start(waiting: List[Tuple[float, Optional[datetime]]], now: Optional[datetime] = None,
                 env: Optional[Dict[str, float]] = None) -> Tuple[bool, str]:
    """`waiting` is (score, first seen in the feed) for every post not handled yet."""
    cfg = env if env is not None else {k: _f(k) for k in ("WAKE_SCORE", "WAKE_QUEUE", "WAKE_MAX_WAIT_MIN")}
    score, queue, max_wait = cfg.get("WAKE_SCORE", 0), cfg.get("WAKE_QUEUE", 0), cfg.get("WAKE_MAX_WAIT_MIN", 0)
    if not (score or queue or max_wait):
        return True, "no wake thresholds set"
    if not waiting:
        return False, "nothing waiting"
    now = now or datetime.now(timezone.utc)
    best = max(s for s, _ in waiting)
    if score and best >= score:
        return True, f"a waiting post scores {best:.2f} (threshold {score:g})"
    if queue and len(waiting) >= queue:
        return True, f"{len(waiting)} posts waiting (threshold {queue:g})"
    oldest = max(((now - seen).total_seconds() / 60 for _, seen in waiting if seen), default=0.0)
    if max_wait and oldest >= max_wait:
        return True, f"a post has waited {oldest:.0f} min (limit {max_wait:g})"
    return False, f"{len(waiting)} waiting, best score {best:.2f}, longest wait {oldest:.0f} min"
