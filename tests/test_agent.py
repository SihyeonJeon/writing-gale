import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agent import loop, tools  # noqa: E402


class AgentLoop(unittest.TestCase):
    def test_tool_round_trip_and_trace(self):
        reg = {"lookup": tools.Tool("lookup", "d", {"type": "object", "properties": {}, "required": []},
                                    lambda q: {"results": [{"url": "https://example.org/a", "snippet": q}]})}
        script = [
            {"tool_calls": [{"id": "1", "function": {"name": "lookup", "arguments": '{"q": "x"}'}}]},
            {"tool_calls": [{"id": "2", "function": {"name": "missing", "arguments": "{}"}}]},
            {"content": "done"},
        ]
        seen = []

        def chat(messages, specs):
            seen.append(len(messages))
            return script[len(seen) - 1]

        answer, trace = loop.run("s", loop.user_message("u"), chat=chat, registry=reg)
        self.assertEqual(answer, "done")
        self.assertEqual(trace[0]["urls"], ["https://example.org/a"])
        self.assertIn("unknown tool", trace[1]["error"])

    def test_last_step_has_no_tools(self):
        offered = []

        def chat(messages, specs):
            offered.append(len(specs))
            return {"content": "a"} if not specs else {"tool_calls": [{"id": "1", "function": {"name": "nope", "arguments": "{}"}}]}

        answer, _ = loop.run("s", loop.user_message("u"), chat=chat, max_steps=3)
        self.assertEqual(answer, "a")
        self.assertEqual(offered[-1], 0)

    def test_backend_returns_schema_json_and_seen_urls(self):
        from agent import backend

        reg = {"web_search": tools.Tool("web_search", "d", {"type": "object", "properties": {}, "required": []},
                                        lambda query: {"results": [{"url": "https://example.org/a"}]})}
        calls = []

        def chat(messages, specs, schema=None):
            calls.append((bool(specs), schema))
            if schema:
                return {"content": 'Here: {"decision": "NOTE"}'}
            if len(calls) == 1:
                return {"tool_calls": [{"id": "1", "function": {"name": "web_search", "arguments": '{"query": "q"}'}}]}
            return {"content": "fact, https://example.org/a"}

        out = backend.search_json_response("post", {"type": "object"}, chat=chat, registry=reg)
        self.assertEqual(out["decision"], "NOTE")
        self.assertEqual(out["_cited_urls"], ["https://example.org/a"])
        self.assertEqual(calls[-1][0], False)

        out = backend.search_json_response("compare", {"type": "object"}, search=False, chat=chat, registry=reg)
        self.assertEqual(out["_cited_urls"], [])


if __name__ == "__main__":
    unittest.main()
