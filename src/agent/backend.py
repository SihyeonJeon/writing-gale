"""
Drop-in replacement for the hosted model call: same inputs and outputs as
note_writer.llm_util.get_grok_search_json_response, done by an open-weight model with our own tools.

With search: the model first researches with tools (agent.loop), then a second call turns the post and
its findings into JSON matching the schema. "_cited_urls" are the URLs the tools actually returned.
"""

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from agent import loop, tools as toolbox

# The question is whether what a reader takes away is false. Of 267 rated notes by API writers, the post's main point
# still stood after the note in 19% of the Helpful ones and 48% of the Not Helpful ones (tools/check_review.py, relate).
# These inputs used to ask for context the post leaves out as well; without that, notes that leave the main point
# standing went from 29 of 73 to 17 of 69 on the same 174 posts, and notes that overturn it from 38 to 44.
RESEARCH_SYSTEM = (
    "You research a post on X for a Community Note: a short correction backed by sources. Use the tools to find out "
    "whether what a reader takes away from the post is false, and what primary and reputable sources state about it. "
    "Read a page before relying on it; do not rely on memory for facts, dates or URLs. When you have enough, or the "
    "tools find nothing, answer with your findings: each fact with the exact URL of the page that states it."
)
ANSWER_SYSTEM = "Answer with JSON only, matching the requested schema. Use only facts and URLs from the findings and the post."


def _parse(text: str) -> Dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)  # a model that wraps its JSON in prose or a code fence
        if not m:
            raise
        return json.loads(m.group(0))


def research_input(prompt: str) -> str:
    """The post and its context, without the note-writing instructions that precede it. Given those, the
    research step drafts the note itself and the writer then repeats that draft."""
    i = prompt.rfind("\nPost:\n")
    return prompt[i + 1:] if i >= 0 else prompt


def open_cited() -> bool:
    return os.getenv("OPEN_CITED") == "1"


def unread_pages(findings: str, trace: List[Dict], registry) -> List[Dict]:
    """The pages the findings cite that research never opened, opened now, as further trace entries."""
    reader = (toolbox.available() if registry is None else registry).get("read_page")
    read = {str(t["args"].get("url")).rstrip("/") for t in trace if t["tool"] == "read_page" and isinstance(t["args"], dict) and not t["error"]}
    cited = [u for u in dict.fromkeys(u.rstrip("/.,;:*") for u in re.findall(r"https?://[^\s<>\"\])]+", findings)) if u not in read][:4]
    if not reader or not cited:
        return []

    def one(u):
        try:
            result = reader.fn(url=u)
        except Exception as e:
            result = {"error": f"{type(e).__name__}: {e}"}
        return {"tool": "read_page", "args": {"url": u}, "urls": [] if result.get("error") else [u], "error": result.get("error"),
                "result": json.dumps(result, ensure_ascii=False)[:loop.MAX_TOOL_CHARS]}

    with ThreadPoolExecutor(4) as ex:
        return list(ex.map(one, cited))


def usd() -> float:
    """Spend so far, from token counts and the per-million prices in QWEN_USD_PER_M_INPUT / _OUTPUT
    (for a self-hosted GPU these are whatever the operator measured; 0 when unset)."""
    return (loop.TOKENS["input"] * float(os.getenv("QWEN_USD_PER_M_INPUT") or 0)
            + loop.TOKENS["output"] * float(os.getenv("QWEN_USD_PER_M_OUTPUT") or 0)) / 1e6


def search_json_response(prompt: str, schema: Dict, image_urls: Optional[List[str]] = None, search: bool = True,
                         chat=loop.http_chat, registry=None) -> Dict:
    user = loop.user_message(prompt, image_urls)
    findings, trace, hosts = "", [], []

    def research_chat(m, t):
        msg = chat(m, t)
        hosts.append(msg.get("_host"))
        return msg

    if search:
        findings, trace = loop.run(RESEARCH_SYSTEM, loop.user_message(research_input(prompt), image_urls),
                                   chat=research_chat, registry=registry)
        if open_cited():
            trace = trace + unread_pages(findings, trace, registry)
    # The writer quotes sources word for word, so it gets what the tools returned, not only the summary of it.
    returned = "\n\n".join(f'{t["tool"]} {json.dumps(t["args"], ensure_ascii=False)}:\n{t["result"][:3000]}' for t in trace if not t["error"])
    final_user = user if not search else loop.user_message(
        prompt + "\n\nFindings from your research (tools: " + ", ".join(sorted({t["tool"] for t in trace}) or ["none"]) + "):\n"
        + (findings or "The research ended without a summary.")
        + ("\n\nWhat the tools returned:\n" + returned if returned else ""), image_urls,
    )
    ask = [{"role": "system", "content": ANSWER_SYSTEM}, final_user]
    msg = chat(ask, [], schema)
    try:
        result = _parse(msg.get("content") or "")
    except json.JSONDecodeError:  # an empty or cut-off answer: ask once more instead of losing the research
        hosts.append(msg.get("_host"))
        msg = chat(ask, [], schema)
        result = _parse(msg.get("content") or "")
    result["_cited_urls"] = list(dict.fromkeys(u for t in trace for u in t["urls"]))
    result["_tool_trace"] = [{"tool": t["tool"], "args": t["args"], "error": t["error"]} for t in trace]
    result["_tool_text"] = " ".join(t["result"] for t in trace if not t["error"])  # what the model was shown
    result["_findings"] = findings[:4000]  # kept in the ledger, to trace why a post got no note
    result["_hosts"] = hosts + [msg.get("_host")]  # which host served each call, the answer last
    return result
