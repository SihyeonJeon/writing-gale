"""X's own daily writing limit for this writer (GET /2/notes/quota). It moves with how our notes are rated."""
import time
from typing import Any, Dict, Optional

from cnapi.xurl_util import run_xurl

REREAD_S = 180
_LAST: Dict[str, Any] = {"at": None, "quota": None}


def writing_quota() -> Optional[Dict[str, int]]:
    """{"limit", "written", "remaining"}, read at most every REREAD_S seconds; None when X does not answer."""
    if _LAST["at"] is None or time.monotonic() - _LAST["at"] >= REREAD_S:
        try:
            d = run_xurl(["xurl", "/2/notes/quota"])["data"]
            quota = {"limit": int(d["daily_writing_limit"]), "written": int(d["notes_written_in_past_24_hours"]),
                     "remaining": int(d["remaining_quota"]) if d.get("can_write_notes", True) else 0}
        except Exception as e:
            print(f"X's daily writing limit could not be read ({type(e).__name__}); going by our own count")
            quota = None
        _LAST.update(at=time.monotonic(), quota=quota)
    return _LAST["quota"]
