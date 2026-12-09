"""
Research loop for an open-weight model served behind an OpenAI-compatible chat endpoint (vLLM,
llama.cpp server, ...). The model has no built-in search: it asks for tools (see tools.py), this loop runs
them and hands the results back, until the model answers or the step budget runs out.

Environment: QWEN_BASE_URL (e.g. https://host/v1), QWEN_API_KEY (optional), QWEN_MODEL, and optionally
QWEN_WRITER_MODEL (the model name for the final structured answer, e.g. a LoRA adapter on the same server).
"""

import json
import os
from typing import Callable, Dict, List, Optional, Tuple

import requests

from agent import tools as toolbox

MAX_STEPS = 8
MAX_TOOL_CHARS = 6000  # per tool result handed back to the model

Chat = Callable[[List[Dict], List[Dict]], Dict]  # (messages, tool specs) -> assistant message


TOKENS = {"calls": 0, "input": 0, "output": 0}  # per process, for cost reporting


def http_chat(messages: List[Dict], tool_specs: List[Dict], schema: Optional[Dict] = None) -> Dict:
    """One chat completion. With `schema`, the answer must be JSON matching it (guided decoding)."""
    # The wording adapter, when one is served, writes the final answer; research stays with the base model.
    model = (schema and os.getenv("QWEN_WRITER_MODEL")) or os.environ["QWEN_MODEL"]
    body: Dict = {"model": model, "messages": messages, "temperature": 0.2,
                  "max_tokens": int(os.getenv("QWEN_MAX_TOKENS") or 2000)}
    thinking = os.getenv("QWEN_THINKING") == "1"  # reasoning tokens are most of the output; off by default
    if "openrouter.ai" in os.environ["QWEN_BASE_URL"]:
        body["reasoning"] = {"enabled": thinking}
        if os.getenv("OPENROUTER_PROVIDERS"):  # e.g. "deepinfra,novita": keep to hosts that serve the open weights
            body["provider"] = {"only": os.environ["OPENROUTER_PROVIDERS"].split(","), "allow_fallbacks": False}
    else:
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
    if tool_specs:
        body["tools"] = tool_specs
    if schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema, "strict": True}}
    r = requests.post(
        os.environ["QWEN_BASE_URL"].rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {os.getenv('QWEN_API_KEY', 'none')}"}, json=body, timeout=600,
    )
    r.raise_for_status()
    data = r.json()
    usage = data.get("usage") or {}
    TOKENS["calls"] += 1
    TOKENS["input"] += usage.get("prompt_tokens") or 0
    TOKENS["output"] += usage.get("completion_tokens") or 0
    return data["choices"][0]["message"]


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
    registry = toolbox.available() if registry is None else registry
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
