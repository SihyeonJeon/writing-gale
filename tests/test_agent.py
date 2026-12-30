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





class RefusedQuery(unittest.TestCase):
    def test_one_refused_query_is_not_an_outage(self):
        import os
        from unittest.mock import Mock, patch
        from agent import tools
        with patch.dict(os.environ, {"SEARCH_PROVIDER": "keenable"}), patch.object(tools.requests, "post") as post:
            post.return_value = Mock(status_code=403, text='{"error":"Upstream forbidden"}')
            self.assertIn("error", tools.web_search("x"))
            post.return_value = Mock(status_code=403, text="blocked")
            with self.assertRaises(tools.SearchUnavailable):
                tools.web_search("x")



if __name__ == "__main__":
    unittest.main()


class _Resp:
    def __init__(self, data, status=200):
        self._data, self.status_code = data, status

    def json(self):
        return self._data

    def raise_for_status(self):
        pass


class Dispatch(unittest.TestCase):
    def test_thresholds(self):
        from datetime import datetime, timedelta, timezone
        import dispatch
        now = datetime(2026, 12, 7, 12, tzinfo=timezone.utc)
        ago = lambda m: now - timedelta(minutes=m)
        cfg = {"WAKE_SCORE": 5, "WAKE_QUEUE": 3, "WAKE_MAX_WAIT_MIN": 60}
        self.assertTrue(dispatch.should_start([(1.0, None)], now, {})[0])
        self.assertFalse(dispatch.should_start([], now, cfg)[0])
        self.assertFalse(dispatch.should_start([(1.0, ago(10)), (2.0, None)], now, cfg)[0])
        self.assertTrue(dispatch.should_start([(6.0, ago(1))], now, cfg)[0])
        self.assertTrue(dispatch.should_start([(1.0, ago(1))] * 3, now, cfg)[0])
        self.assertTrue(dispatch.should_start([(1.0, ago(61))], now, cfg)[0])


class FactCheckSearch(unittest.TestCase):
    def test_query_is_limited_to_fact_check_sites_and_counts_as_a_search(self):
        from unittest.mock import patch
        from agent import tools
        with patch.object(tools, "web_search", return_value={"results": []}) as ws:
            tools.fact_check_search("Eiffel Tower moved")
        q = ws.call_args.args[0]
        self.assertTrue(q.startswith("Eiffel Tower moved "))
        self.assertIn("site:snopes.com", q)
        self.assertIn("site:maldita.es", q)

    def test_offered_only_for_posts_with_media(self):
        import os
        from unittest.mock import patch
        from agent import tools
        with patch.dict(os.environ, {"SEARCH_PROVIDER": "keenable"}):
            loop.start_post(media=False)
            self.assertNotIn("fact_check_search", tools.available())
            loop.start_post(media=True)
            self.assertIn("fact_check_search", tools.available())
            loop.start_post()
