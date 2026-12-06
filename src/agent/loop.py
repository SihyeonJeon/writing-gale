"""
Research loop for an open-weight model served behind an OpenAI-compatible chat endpoint (vLLM,
llama.cpp server, ...). The model has no built-in search: it asks for tools (see tools.py), this loop runs
them and hands the results back, until the model answers or the step budget runs out.

Environment: QWEN_BASE_URL (e.g. https://host/v1), QWEN_API_KEY (optional), QWEN_MODEL.
"""

import json
import os
from typing import Callable, Dict, List, Optional, Tuple

import requests

from agent import tools as toolbox

MAX_STEPS = 8
MAX_TOOL_CHARS = 6000  # per tool result handed back to the model

Chat = Callable[[List[Dict], List[Dict]], Dict]  # (messages, tool specs) -> assistant message


def http_chat(messages: List[Dict], tool_specs: List[Dict]) -> Dict:
    r = requests.post(
        os.environ["QWEN_BASE_URL"].rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {os.getenv('QWEN_API_KEY', 'none')}"},
        json={"model": os.environ["QWEN_MODEL"], "messages": messages, "tools": tool_specs, "temperature": 0.2},
        timeout=300,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]


def user_message(text: str, image_urls: Optional[List[str]] = None) -> Dict:
    if not image_urls:
        return {"role": "user", "content": text}
    return {"role": "user", "content": [{"type": "text", "text": text}] + [
        {"type": "image_url", "image_url": {"url": u}} for u in image_urls
    ]}


def run(system: str, user: Dict, chat: Chat = http_chat, registry: Optional[Dict[str, toolbox.Tool]] = None,
        max_steps: int = MAX_STEPS) -> Tuple[str, List[Dict]]:
    """Returns (final answer text, trace). The trace lists every tool call with its arguments and the
    URLs it returned, so later checks can require that a cited page was actually seen."""
    registry = toolbox.REGISTRY if registry is None else registry
    specs = [t.spec() for t in registry.values()]
    messages: List[Dict] = [{"role": "system", "content": system}, user]
    trace: List[Dict] = []
    for step in range(max_steps):
        last = step == max_steps - 1
        msg = chat(messages, [] if last else specs)  # no tools on the last step: the model must answer
        calls = msg.get("tool_calls") or []
        if not calls:
            return msg.get("content") or "", trace
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
        for call in calls:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
                result = registry[name].fn(**args) if name in registry else {"error": f"unknown tool {name}"}
            except Exception as e:  # a failed tool is reported to the model, not fatal
                args, result = call["function"].get("arguments"), {"error": f"{type(e).__name__}: {e}"}
            trace.append({"tool": name, "args": args, "urls": toolbox.urls_in(result), "error": result.get("error") if isinstance(result, dict) else None})
            messages.append({"role": "tool", "tool_call_id": call.get("id", name), "content": json.dumps(result, ensure_ascii=False)[:MAX_TOOL_CHARS]})
    return "", trace
