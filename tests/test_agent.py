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


class _Resp:
    def __init__(self, data, status=200):
        self._data, self.status_code = data, status

    def json(self):
        return self._data

    def raise_for_status(self):
        pass


class Research(unittest.TestCase):
    def setUp(self):
        import os
        from agent import harnyx
        self.h, self.os = harnyx, os
        os.environ.update(HARNYX_API_KEY="k", HARNYX_ARTIFACT_ID="a1")
        harnyx.SPENT.update(tasks=0, usd=0.0)

    def tearDown(self):
        for k in ("HARNYX_API_KEY", "HARNYX_ARTIFACT_ID", "HARNYX_DAILY_TASKS"):
            self.os.environ.pop(k, None)

    def test_task_is_polled_and_charged(self):
        sent = {}

        def post(url, headers, json, timeout):
            sent.update(json=json, key=headers["Idempotency-Key"])
            return _Resp({"id": "t1", "status": "queued"})

        states = [{"id": "t1", "status": "in_progress"},
                  {"id": "t1", "status": "completed", "output": "It is from 2019.", "credits_charged": "0.10",
                   "citations": [{"url": "https://example.org/p", "title": "P", "excerpts": ["2019"]}, None]}]
        out = self.h.research("when?", post=post, get=lambda *a, **k: _Resp(states.pop(0)), sleep=lambda s: None)
        self.assertEqual(out["sources"][0]["url"], "https://example.org/p")
        self.assertEqual(sent["json"]["artifact_id"], "a1")
        self.assertIs(sent["json"]["post_processing"], False)
        self.assertAlmostEqual(self.h.SPENT["usd"], 0.10)

    def test_daily_limit_and_failure(self):
        self.os.environ["HARNYX_DAILY_TASKS"] = "5"
        self.assertIn("limit", self.h.research("q", tasks_last_24h=lambda: 5)["error"])
        failed = {"id": "t", "status": "failed", "error": {"code": "insufficient_credits", "message": "no credits"}, "credits_charged": "0.00"}
        out = self.h.research("q", post=lambda *a, **k: _Resp(failed), tasks_last_24h=lambda: 0)
        self.assertIn("insufficient_credits", out["error"])

    def test_bonus_lists_and_tool_offer(self):
        data = {"active_parameter_artifact_ids": ["a1"], "total_parameter_artifact_ids": []}
        self.assertEqual(self.h.bonus_lists(get=lambda *a, **k: _Resp(data)), ["active"])
        self.assertIn("research", tools.available())
        self.assertNotIn("web_search", tools.available())
        del self.os.environ["HARNYX_API_KEY"]
        self.assertNotIn("research", tools.available())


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
