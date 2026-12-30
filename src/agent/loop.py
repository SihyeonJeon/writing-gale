"""
Research loop for an open-weight model served behind an OpenAI-compatible chat endpoint (vLLM,
llama.cpp server, ...). The model has no built-in search: it asks for tools (see tools.py), this loop runs
them and hands the results back, until the model answers or the step budget runs out.

Environment: QWEN_BASE_URL (e.g. https://host/v1), QWEN_API_KEY (optional), QWEN_MODEL, and optionally
QWEN_WRITER_MODEL (the model name for the final structured answer, e.g. a LoRA adapter on the same server).
"""

import json
import os
import threading
import re
from typing import Callable, Dict, List, Optional, Tuple

import requests

from agent import tools as toolbox

MAX_STEPS = 8
SEARCHES_PER_POST = int(os.getenv("SEARCHES_PER_POST") or 5)  # paid per query
MAX_TOOL_CHARS = 6000  # per tool result handed back to the model

Chat = Callable[[List[Dict], List[Dict]], Dict]  # (messages, tool specs) -> assistant message


TOKENS = {"calls": 0, "input": 0, "output": 0}  # per process, for cost reporting
HOSTS: Dict[str, int] = {}  # calls per hosting provider, when the endpoint names it
_post = threading.local()  # one post per worker thread: its searches are counted across draft, repair and review


def start_post(media: bool = False) -> None:
    _post.searches = 0
    toolbox.POST.media = media


def http_chat(messages: List[Dict], tool_specs: List[Dict], schema: Optional[Dict] = None) -> Dict:
    """One chat completion. With `schema`, the answer must be JSON matching it (guided decoding)."""
    # The wording adapter, when one is served, writes the final answer; research stays with the base model.
    model = (schema and os.getenv("QWEN_WRITER_MODEL")) or os.environ["QWEN_MODEL"]
    # Reasoning tokens are most of the output, so it is off for research. The final answer (schema) may reason:
    # with it on, Gemma 4 31B spread its notes over one, two and three links like people's Helpful notes on the same
    # posts (2% -> 5% three-link notes) at the same judged accuracy (120 posts).
    thinking = os.getenv("QWEN_THINKING") == "1" or bool(schema and os.getenv("QWEN_WRITER_THINKING") == "1")
    # Sampling from the Qwen3.8-27B model card; the same values were used when Gemma 4 31B was measured on 120 posts.
    sampling = ({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0} if thinking
                else {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5})
    body: Dict = {"model": model, "messages": messages, **sampling,
                  "max_tokens": int(os.getenv("QWEN_MAX_TOKENS") or (6000 if thinking else 2000))}
    if "openrouter.ai" in os.environ["QWEN_BASE_URL"]:
        body["reasoning"] = {"enabled": thinking}
        # Hosts that serve the weights at 8 bits or more; 4-bit hosts are left out.
        body["provider"] = {"quantizations": (os.getenv("OPENROUTER_QUANTIZATIONS") or "fp8,fp16,bf16").split(",")}
        if os.getenv("OPENROUTER_PROVIDERS"):  # e.g. "deepinfra,novita"
            body["provider"].update({"only": os.environ["OPENROUTER_PROVIDERS"].split(","), "allow_fallbacks": False})
    else:
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
    if tool_specs:
        body["tools"] = tool_specs
        # The first turn has to use a tool. Of our notes written without a search 4 of 14 were rated Not Helpful, against
        # 6 of 114 with one (tools/check_effort.py): one said "no evidence" of a report that was in the news that day.
        if os.getenv("FIRST_TOOL", "1") == "1" and not any(m["role"] == "tool" for m in messages):
            body["tool_choice"] = "required"
    if schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema, "strict": True}}
    for attempt in range(3):
        r = requests.post(
            os.environ["QWEN_BASE_URL"].rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {os.getenv('QWEN_API_KEY', 'none')}"}, json=body, timeout=600,
        )
        r.raise_for_status()
        try:
            data = r.json()
            message = data["choices"][0]["message"]
        except (ValueError, KeyError, IndexError):  # a host sometimes answers with an empty or broken body
            if attempt == 2:
                raise
            continue
        if message.get("tool_calls") or (message.get("content") or "").strip() or attempt == 2:
            break  # an empty answer loses the whole research, so it is asked for again
    usage = data.get("usage") or {}
    TOKENS["calls"] += 1
    if data.get("provider"):
        HOSTS[data["provider"]] = HOSTS.get(data["provider"], 0) + 1
    data["choices"][0]["message"]["_host"] = data.get("provider")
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
        if last:  # no tools on the last step: the model must answer, and is told so
            messages.append({"role": "user", "content": "No more tool calls are available. Write your findings now from what the tools returned."})
        msg = chat(messages, [] if last else specs)
        calls = msg.get("tool_calls") or []
        if not calls:
            # A tool call written out as text (the model asking for a tool it no longer has) is not a finding.
            return re.sub(r"(?s)<tool_call>.*?(</tool_call>|$)", "", msg.get("content") or "").strip(), trace
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
        for call in calls:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
                if name in ("web_search", "fact_check_search") and getattr(_post, "searches", 0) >= SEARCHES_PER_POST:
                    result = {"error": f"the {SEARCHES_PER_POST} searches for this post are used; read the pages already found"}
                else:
                    if name in ("web_search", "fact_check_search"):
                        _post.searches = getattr(_post, "searches", 0) + 1
                    result = registry[name].fn(**args) if name in registry else {"error": f"unknown tool {name}"}
            except toolbox.SearchUnavailable:
                raise
            except Exception as e:  # a failed tool is reported to the model, not fatal
                args, result = call["function"].get("arguments"), {"error": f"{type(e).__name__}: {e}"}
            text = json.dumps(result, ensure_ascii=False)[:MAX_TOOL_CHARS]
            trace.append({"tool": name, "args": args, "urls": toolbox.urls_in(result), "error": result.get("error") if isinstance(result, dict) else None, "result": text})
            messages.append({"role": "tool", "tool_call_id": call.get("id", name), "content": text})
    return "", trace
