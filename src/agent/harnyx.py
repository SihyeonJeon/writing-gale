"""
Research tasks on the Harnyx Research API (https://harnyx.ai/docs): one request, an answer with the
pages it came from. A task is run by one "artifact" (a research agent with a fixed set of models).

Environment:
  HARNYX_API_KEY       account key
  HARNYX_ARTIFACT_ID   which artifact runs the task. For the open-weight bonus it must be on the public
                       list at /v1/research/wsdm/bonuses; bonus_lists() reports which lists it is on.
  HARNYX_DAILY_TASKS   optional cap on tasks per rolling 24h (0 or unset = no cap)

Model-assisted post-processing is switched off, so only the artifact's own models touch the answer.
"""

import os
import time
import uuid
from typing import Callable, Dict, List, Optional

import requests

BASE = "https://api.harnyx.ai/v1/research"
POLL_SECONDS = 2.0
TIMEOUT_SECONDS = 300.0

SPENT = {"tasks": 0, "usd": 0.0}  # per process


def configured() -> bool:
    return bool(os.getenv("HARNYX_API_KEY") and os.getenv("HARNYX_ARTIFACT_ID"))


def bonus_lists(artifact_id: Optional[str] = None, get=requests.get) -> List[str]:
    """Which bonus lists ('active', 'total') the artifact is on right now. The list is live and public."""
    artifact_id = artifact_id or os.environ["HARNYX_ARTIFACT_ID"]
    r = get(f"{BASE}/wsdm/bonuses", timeout=20)
    r.raise_for_status()
    data = r.json()
    return [name for name, key in (("active", "active_parameter_artifact_ids"), ("total", "total_parameter_artifact_ids"))
            if artifact_id in (data.get(key) or [])]


def research(question: str, schema: Optional[Dict] = None, post=requests.post, get=requests.get,
             sleep: Callable[[float], None] = time.sleep, tasks_last_24h: Optional[Callable[[], int]] = None) -> Dict:
    """Run one research task and wait for it. Returns {"answer", "sources": [{url, title, excerpts}]}
    or {"error"}. The idempotency key is reused on a retried POST, so a lost response is not billed twice."""
    cap = int(os.getenv("HARNYX_DAILY_TASKS") or 0)
    if cap and tasks_last_24h and tasks_last_24h() + SPENT["tasks"] >= cap:
        return {"error": "daily research task limit reached"}
    headers = {"Authorization": f"Bearer {os.environ['HARNYX_API_KEY']}", "Idempotency-Key": str(uuid.uuid4())}
    body: Dict = {"input": question, "artifact_id": os.environ["HARNYX_ARTIFACT_ID"], "post_processing": False}
    if schema:
        body["output_schema"] = schema
    task = None
    for attempt in range(2):
        try:
            r = post(f"{BASE}/tasks", headers=headers, json=body, timeout=30)
            r.raise_for_status()
            task = r.json()
            break
        except requests.RequestException as e:
            if attempt:
                return {"error": f"research request failed: {e}"}
    waited = 0.0
    while task.get("status") in ("queued", "in_progress"):
        if waited >= TIMEOUT_SECONDS:
            return {"error": "research did not finish in time", "task_id": task.get("id")}
        sleep(POLL_SECONDS)
        waited += POLL_SECONDS
        try:
            r = get(f"{BASE}/tasks/{task['id']}", headers={"Authorization": headers["Authorization"]}, timeout=30)
            if r.status_code == 429:
                sleep(POLL_SECONDS * 4)
                waited += POLL_SECONDS * 4
                continue
            r.raise_for_status()
            task = r.json()
        except requests.RequestException:
            continue
    SPENT["tasks"] += 1
    SPENT["usd"] += float(task.get("credits_charged") or 0)
    if task.get("status") != "completed":
        err = task.get("error") or {}
        return {"error": f"research failed: {err.get('code')} {err.get('message')}".strip()}
    sources = [{"url": c["url"], "title": c.get("title"), "excerpts": (c.get("excerpts") or [])[:3]}
               for c in (task.get("citations") or []) if c and c.get("url")]
    return {"answer": task.get("output"), "sources": sources}
