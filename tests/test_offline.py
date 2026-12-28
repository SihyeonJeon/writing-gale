"""
Offline checks: no network, no API keys, no LLM calls. CI runs these before the writer so a broken push
fails here instead of spending credits.

uv run python -m unittest discover -s tests
"""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import ledger  # noqa: E402
import outcomes  # noqa: E402
from check_scores import admission_report  # noqa: E402
from data_models import Media, Post, PostWithContext  # noqa: E402
from note_writer import critic  # noqa: E402
from note_writer.gates import _landed_elsewhere, check_note, normalize_note, unseen_urls  # noqa: E402
from note_writer.support import specifics, unsupported_specifics  # noqa: E402
from note_writer.write_note import NOTE_RESPONSE_SCHEMA, _get_prompt_for_note_writing  # noqa: E402
from selection import prefilter_reason, rank_posts  # noqa: E402


def _post(text: str, hours_ago: float = 1.0, media: bool = False, likes: int = 0, pid: str = "1") -> PostWithContext:
    return PostWithContext(
        post=Post(
            post_id=pid,
            author_id="a",
            created_at=datetime.now(timezone.utc) - timedelta(hours=hours_ago),
            text=text,
            media=[Media(media_key="m", media_type="photo", url="https://pbs.twimg.com/x.jpg")] if media else [],
            public_metrics={"like_count": likes},
        )
    )


def _all_required(schema: dict) -> bool:
    """xAI strict json_schema: every object lists all its properties as required."""
    if schema.get("type") == "object":
        if set(schema.get("required", [])) != set(schema.get("properties", {})):
            return False
        return all(_all_required(v) for v in schema["properties"].values())
    if schema.get("type") == "array":
        return _all_required(schema["items"])
    return True


class Gates(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(
            normalize_note("Community Note: From 2019 \u2014 not 2024 https://a.com/x\u2013y"),
            "From 2019 \u2014 not 2024\n\nhttps://a.com/x\u2013y",
        )
        self.assertEqual(normalize_note("Rose 3\u20135% https://b.org"), "Rose 3\u20135%\n\nhttps://b.org")
        self.assertEqual(normalize_note("Seen on a site (https://a.com/x) and more."), "Seen on a site and more.\n\nhttps://a.com/x")
        # a link in the middle moves to the end, each link on its own line, no leftover punctuation
        self.assertEqual(
            normalize_note("From a 1981 book. https://a.org/b No other record exists. https://c.org/d."),
            "From a 1981 book. No other record exists.\n\nhttps://a.org/b\nhttps://c.org/d",
        )
        once = normalize_note("Point one. https://a.org/b https://c.org/d")
        self.assertEqual(normalize_note(once), once)

    def test_unseen(self):
        seen = ["https://www.reuters.com/world/a-b/", "https://apnews.com/article/x"]
        self.assertEqual(unseen_urls(["https://reuters.com/world/a-b"], seen), [])
        self.assertEqual(unseen_urls(["https://apnews.com/other"], seen), ["https://apnews.com/other"])
        self.assertEqual(unseen_urls(["https://made-up.org/p"], seen), ["https://made-up.org/p"])

    def test_check_note(self):
        good = "The video is from a 2019 protest in Santiago, Chile. https://apnews.com/article/x"
        self.assertTrue(check_note(good, check_urls=False).ok)
        self.assertFalse(check_note(good, check_urls=False, seen_urls=["https://bbc.com/a"]).ok)
        self.assertFalse(check_note("No source here", check_urls=False).ok)
        self.assertFalse(check_note("Obviously false https://x.org", check_urls=False).ok)
        self.assertFalse(check_note("See https://grok.com/share/abc", check_urls=False).ok)
        self.assertTrue(check_note("So, the photo is from 2019. https://a.org/b", check_urls=False).ok)
        self.assertFalse(check_note("The clip is a game-changer for the case. https://a.org/b", check_urls=False).ok)
        self.assertEqual(normalize_note("The photo is from 2019! https://a.org/b"), "The photo is from 2019!\n\nhttps://a.org/b")


class Support(unittest.TestCase):
    NOTE = "The Army describes a detonation of lead azide at the Iowa plant affecting 148 square miles. https://army.mil/a"

    def test_specifics(self):
        nums, names = specifics(self.NOTE)
        self.assertEqual(nums, ["148"])
        self.assertEqual(names, ["Army", "Iowa"])

    def test_dates_and_possessives(self):
        nums, names = specifics("Per Janine Roberts' 1981 book, the blast on Nov. 25, 2026 and 3 March 2024 hit Texas. https://a.org")
        self.assertEqual(nums, ["1981", "2024", "2026"])
        self.assertEqual(names, ["Janine", "Roberts", "Texas"])

    def test_missing_and_present(self):
        page = ("the army announced a controlled detonation of lead azide in iowa. " * 40)
        self.assertEqual(unsupported_specifics(self.NOTE, {"https://army.mil/a": page}), ["148"])
        self.assertEqual(unsupported_specifics(self.NOTE, {"https://army.mil/a": page + " 148 square miles"}), [])
        # unreadable or thin pages: can't check, so no complaint
        self.assertEqual(unsupported_specifics(self.NOTE, {"https://army.mil/a": None}), [])

    def test_soft_redirect(self):
        self.assertTrue(_landed_elsewhere("https://a.com/news/x", "https://a.com/"))
        self.assertFalse(_landed_elsewhere("https://a.com/news/x", "https://a.com/news/x-new"))
        self.assertFalse(_landed_elsewhere("https://a.com/", "https://www.a.com/"))


class Benchmark(unittest.TestCase):
    def test_lookup(self):
        import benchmark as b
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "exemplars.jsonl").write_text("\n".join(json.dumps(x) for x in [
                {"id": "1", "post_id": "10", "text": "The video shows a fireworks factory explosion in Malta in June, not Ukraine. https://bbc.com/a"},
                {"id": "2", "post_id": "11", "text": "The bridge photo is from a 2019 flood in Venice. https://reuters.com/b"},
                {"id": "3", "post_id": "12", "text": "Senate rules require sixty votes for cloture. https://senate.gov/c"},
            ]))
            (Path(d) / "domains.json").write_text(json.dumps({"base": {"notes": 1000, "helpful": 0.1, "not_helpful": 0.02},
                "domains": {"bad.example": {"notes": 300, "helpful": 0.05, "not_helpful": 0.06}, "ok.example": {"notes": 300, "helpful": 0.1, "not_helpful": 0.02}}}))
            (Path(d) / "posts.json").write_text(json.dumps({"10": [3, 1], "11": [1, 0]}))
            (Path(d) / "cards.json").write_text(json.dumps({"base_helpful": 0.11, "notes": 1000, "days": 365,
                "cards": [{"opening": "this is not a", "notes": 500, "authors": 200, "helpful": 0.16, "media": False, "examples": ["This is not a law. https://a.org"]},
                          {"opening": "this video is ai", "notes": 900, "authors": 300, "helpful": 0.23, "media": True, "examples": ["This video is AI-generated. https://b.org"]}],
                "avoid": [{"opening": "there is no evidence", "notes": 2000, "authors": 1000, "helpful": 0.07}]}))
            old = b.DIR
            b.DIR = Path(d)
            for f in (b._index, b._domains, b._posts, b._cards):
                f.cache_clear()
            try:
                media_first = b.cards_for_prompt(True)
                self.assertLess(media_first.index("this video is ai"), media_first.index("this is not a"))
                text_first = b.cards_for_prompt(False)
                self.assertLess(text_first.index("this is not a"), text_first.index("this video is ai"))
                self.assertIn("there is no evidence", text_first)
                post = "Huge explosion at a fireworks factory in Malta caught on video"
                self.assertEqual([h["id"] for h in b.similar_helpful_notes(post)], ["1"])
                self.assertEqual(b.similar_helpful_notes(post, post_id="10"), [])  # never the same post
                self.assertIn("bad.example", b.distrusted_domain("https://www.bad.example/x"))
                self.assertIsNone(b.distrusted_domain("https://ok.example/x"))
                self.assertEqual(b.post_outcome("10"), (3, True))
                self.assertIsNone(b.post_outcome("99"))
            finally:
                b.DIR = old
                for f in (b._index, b._domains, b._posts, b._cards):
                    f.cache_clear()

    def test_cjk_tokens(self):
        import benchmark as b
        self.assertIn("地震", b.tokens("東京で地震があった"))


class ReverseImage(unittest.TestCase):
    def test_summarise_and_describe(self):
        from note_writer import reverse_image as ri
        web = {"bestGuessLabels": [{"label": "venice flood 2019"}], "webEntities": [{"description": "Venice"}, {"score": 1}],
               "pagesWithMatchingImages": [
                   {"url": "https://b.example/crop", "pageTitle": "Crop", "partialMatchingImages": [{"url": "x"}]},
                   {"url": "https://a.example/orig", "pageTitle": "Acqua alta", "fullMatchingImages": [{"url": "y"}]}]}
        found = ri.summarise(web)
        self.assertEqual(found["pages"][0]["url"], "https://a.example/orig")  # full matches first
        text = ri.describe_for_prompt(found)
        self.assertIn("venice flood 2019", text)
        self.assertIn("Same image on: https://a.example/orig", text)
        self.assertEqual(ri.describe_for_prompt(None), "")
        self.assertEqual(ri.page_urls(found), ["https://a.example/orig", "https://b.example/crop"])
        self.assertEqual(ri.same_image_urls(found), ["https://a.example/orig"])  # a partial match vouches for nothing
        self.assertIn("Partly similar image, often a different picture, on: https://b.example/crop", text)

    def test_no_key_no_call(self):
        from note_writer import reverse_image as ri
        os.environ.pop("GOOGLE_VISION_API_KEY", None)
        self.assertIsNone(ri.search(_post("photo of a flood", media=True)))


class ImageCheck(unittest.TestCase):
    def test_youtube_thumbnail(self):
        from note_writer import image_check as ic
        for u in ("https://www.youtube.com/watch?v=abcdefghijk", "https://youtu.be/abcdefghijk?t=3", "https://youtube.com/shorts/abcdefghijk"):
            self.assertEqual(ic.lead_image(u), "https://i.ytimg.com/vi/abcdefghijk/hqdefault.jpg")

    def test_a_video_is_compared_at_several_moments(self):
        from note_writer import image_check as ic
        u = "https://youtu.be/abcdefghijk"
        with patch.object(ic, "get_grok_search_json_response", return_value={"relation": "same_scene_or_event", "reason": ""}) as call:
            self.assertEqual(ic.check(u, [u], [], "https://pbs.twimg.com/x.jpg", ["f1", "f2"])[0], [])
            self.assertEqual(len(call.call_args.kwargs["image_urls"]), 6)
            call.return_value = {"relation": "cannot_tell", "reason": "blurry"}
            self.assertEqual(len(ic.check(u, [u], [], "https://pbs.twimg.com/x.jpg", ["f1", "f2"])[0]), 1)
            self.assertEqual(len(ic.check(u, [u], [], "https://pbs.twimg.com/x.jpg")[0]), 1)  # a photo too
            call.return_value = {"relation": "same_image", "reason": ""}
            ic.check(u, [u], [], "https://pbs.twimg.com/x.jpg")
            self.assertEqual(len(call.call_args.kwargs["image_urls"]), 2)

    def test_which_links_need_a_look(self):
        from note_writer import image_check as ic
        self.assertTrue(ic.is_official("https://www.army.mil/article/1"))
        self.assertTrue(ic.is_official("https://science.nasa.gov/x"))
        self.assertFalse(ic.is_official("https://someblog.example/gov"))
        urls = ["https://www.army.mil/a", "https://blog.example/orig", "https://matched.example/p/"]
        verified = ["https://matched.example/p"]
        self.assertTrue(ic.needs_check("https://blog.example/orig", urls, verified, True))
        self.assertFalse(ic.needs_check("", urls, verified, True))                       # no source named
        self.assertFalse(ic.needs_check("https://www.army.mil/a", urls, verified, True))  # official
        self.assertFalse(ic.needs_check("https://matched.example/p/", urls, verified, True))  # search matched it
        self.assertFalse(ic.needs_check("https://other.example/x", urls, verified, True))  # not linked in the note
        self.assertFalse(ic.needs_check("https://blog.example/orig", urls, verified, False))  # post has no image
        self.assertEqual(ic.check("", urls, verified, "https://pbs.twimg.com/x.jpg"), ([], []))

    def test_meta_image_pattern(self):
        from note_writer import image_check as ic
        a = '<meta property="og:image" content="https://a.example/x.jpg">'
        b = "<meta content='/img/y.png' name='twitter:image'>"
        self.assertEqual(next(g for g in ic.META_RE.search(a).groups() if g), "https://a.example/x.jpg")
        self.assertEqual(next(g for g in ic.META_RE.search(b).groups() if g), "/img/y.png")


class Selection(unittest.TestCase):
    def test_prefilter(self):
        self.assertTrue(prefilter_reason(_post("lol")))
        self.assertEqual(prefilter_reason(_post("lol", media=True)), "")
        self.assertEqual(prefilter_reason(_post("This photo shows the 2024 flood in Valencia")), "")
        self.assertEqual(prefilter_reason(_post("東京で昨日大きな地震があり多数の建物が倒壊した")), "")

    def test_checkable(self):
        from selection import checkable_weight
        story = _post("I got in my car and I found my keys, we were shocked")
        claim = _post("BREAKING: officials confirmed 40% of ballots were destroyed")
        self.assertLess(checkable_weight(story), 1.0)
        self.assertGreater(checkable_weight(claim), 1.0)

    def test_rank_prefers_fresh(self):
        ranked = rank_posts([_post("old claim here", 30, likes=90000, pid="old"), _post("new claim here", 1, likes=6900, pid="new")])
        self.assertEqual(ranked[0][0].post.post_id, "new")

    def test_rank_prefers_new_in_feed(self):
        from datetime import datetime, timedelta, timezone
        posts = [_post("same claim here", 8, likes=500, pid="a"), _post("same claim here", 8, likes=500, pid="b")]
        long_ago = datetime.now(timezone.utc) - timedelta(hours=6)
        ranked = rank_posts(posts, first_seen={"a": long_ago})
        self.assertEqual(ranked[0][0].post.post_id, "b")
        self.assertAlmostEqual(ranked[0][1] / ranked[1][1], 1.0 / 0.30, delta=0.05)  # new in feed vs 6h in feed


class Ledger(unittest.TestCase):
    def test_daily_count_and_handled(self):
        with tempfile.TemporaryDirectory() as d:
            os.environ["LEDGER_PATH"] = str(Path(d) / "l.jsonl")
            try:
                ledger.record("1", "submitted", test_mode=True)
                ledger.record("2", "submitted", test_mode=False)
                ledger.record("3", "dry_run", test_mode=True)
                ledger.record("4", "error", test_mode=True)
                old = {"ts": (datetime.now(timezone.utc) - timedelta(hours=30)).isoformat(), "post_id": "5", "decision": "submitted", "test_mode": True}
                with open(os.environ["LEDGER_PATH"], "a") as f:
                    f.write(json.dumps(old) + "\n")
                ledger.record("-", "run_summary", llm_usd=0.25)
                ledger.record("-", "run_summary", llm_usd=0.5)
                self.assertAlmostEqual(ledger.usd_last_24h(), 0.75)
                self.assertEqual(ledger.submitted_last_24h(test_mode=True), 1)
                self.assertEqual(ledger.handled_post_ids(), {"1", "2", "5"})
                self.assertEqual(ledger.handled_post_ids(include_dry_run=True), {"1", "2", "3", "5"})
            finally:
                del os.environ["LEDGER_PATH"]


def _note(i, text, status="", co=None, uv="high"):
    outs = [{"evaluator_type": "UrlValidity", "evaluator_score_bucket": uv.capitalize()}, {"evaluator_type": "HarassmentAbuse", "evaluator_score_bucket": "High"}]
    if co:
        outs.append({"evaluator_type": "ClaimOpinion", "evaluator_score_bucket": co.capitalize()})  # API sends "High"
    return {"id": str(i), "info": {"text": text}, "status": status, "test_result": {"evaluation_outcome": outs}, "test_mode": True}


class Outcomes(unittest.TestCase):
    def test_examples(self):
        notes = [_note(1, "good one", co="high"), _note(2, "bad one", co="low"), _note(3, "meh", co="medium")]
        ex = outcomes.examples_for_prompt(notes)
        self.assertIn("good one", ex)
        self.assertIn("bad one", ex)
        self.assertNotIn("meh", ex)
        self.assertEqual(outcomes.examples_for_prompt([]), "")

    def test_admission(self):
        notes = [_note(i, "n", co="high") for i in range(50)]
        self.assertIn("meets all criteria", admission_report(notes)[-1])
        notes[0] = _note(0, "n", co="high", uv="low")
        notes[1] = _note(1, "n", co="high", uv="low")
        notes[2] = _note(2, "n", co="high", uv="low")
        self.assertIn("not there yet", admission_report(notes)[-1])


class Prompts(unittest.TestCase):
    def test_schemas_strict(self):
        self.assertTrue(_all_required(NOTE_RESPONSE_SCHEMA))
        self.assertTrue(_all_required(critic.CRITIC_SCHEMA))

    def test_prompt_renders(self):
        p = _get_prompt_for_note_writing("Post ID: 1", "\nEXAMPLES\n")
        self.assertIn("Post ID: 1", p)
        self.assertIn("EXAMPLES", p)
        self.assertIn("WRITE NOTE", p)
        self.assertNotIn("do not write a note", p)
        self.assertIn("relies on", critic._prompt("post", "note", ["a guess"]))



class Replies(unittest.TestCase):
    def test_liked_replies_by_people_with_full_links(self):
        from cnapi import replies
        t = lambda text, likes, author="1", urls=(): {"text": text, "author_id": author, "public_metrics": {"like_count": likes}, "entities": {"urls": list(urls)}}
        data = {"data": [t("@a @b This is from a short film", 3), t("@a see https://t.co/x", 0, urls=[{"url": "https://t.co/x", "expanded_url": "https://youtu.be/abc"}]),
                         t("@a Yes, this is genuine footage", 99, author="1720665183188922368"), t("@a lol", 50), t("@c This is from a short film", 1)]}
        with patch.object(replies, "run_xurl", return_value=data) as call:
            got = replies.replies("42")
        asked = [c[0][0][1] for c in call.call_args_list]
        self.assertTrue(any("%28conversation_id%3A42%29%28has%3Alinks%29&" in u for u in asked) and any("%28conversation_id%3A42%29&" in u for u in asked))
        self.assertEqual([r["text"] for r in got], ["see https://youtu.be/abc", "This is from a short film"])
        self.assertEqual(replies.describe_for_prompt([]), "")


if __name__ == "__main__":
    unittest.main()


class TestNoteTarget(unittest.TestCase):
    def test_target_stops_before_research(self):
        from unittest.mock import patch
        import main
        notes = [{"id": str(i)} for i in range(50)]
        with patch.dict(os.environ, {"TEST_NOTE_TARGET": "50"}), \
             patch("main.outcomes.refresh", return_value=notes), \
             patch("main.ledger.all_records", return_value=[]), \
             patch("main.ledger.record"), \
             patch("main.get_posts_eligible_for_notes") as feed:
            main.main(test_mode=True)
            feed.assert_not_called()

    def test_target_limits_batch_and_includes_unlisted_submissions(self):
        from unittest.mock import patch
        import main
        notes = [{"id": str(i)} for i in range(48)]
        records = [{"decision": "submitted", "note_id": "48", "test_mode": True}]
        reserved = []

        def worker_result(post, dry_run, test_mode, submit_guard=None):
            if submit_guard():
                reserved.append(post.post.post_id)

        posts = [_post("Official results announced", pid=str(i)) for i in range(4)]
        with patch.dict(os.environ, {"TEST_NOTE_TARGET": "50"}), \
             patch("main.outcomes.refresh", return_value=notes), \
             patch("main.ledger.all_records", return_value=records), \
             patch("main.ledger.handled_post_ids", return_value=set()), \
             patch("main.ledger.first_seen", return_value={}), \
             patch("main.ledger.seen_post_ids", return_value=set()), \
             patch("main.ledger.submitted_last_24h", return_value=0), \
             patch("main.ledger.record"), \
             patch("main.get_posts_eligible_for_notes", return_value=posts), \
             patch("main._worker", side_effect=worker_result):
            main.main(num_posts=10, concurrency=4, test_mode=True)
            self.assertEqual(len(reserved), 1)


class PostsRatersLookAt(unittest.TestCase):
    def test_picks_come_first_and_fresh_requested_posts_fill_free_places(self):
        # 1 has no request; 2 has one request, no growth and few views; 3 is widely seen; 4, 5 and 6 are asked about more.
        ago = {"1": 5, "2": 5, "3": 1, "4": 10, "5": 20, "6": 90}
        self.assertEqual(self._run_with(ago, submitted=0), ["4", "5", "6", "3", "2"])

    def test_the_last_places_are_kept_for_picks(self):
        self.assertEqual(self._run_with({"2": 5, "3": 1, "4": 10, "5": 20, "6": 90}, submitted=7), ["4", "5", "6", "3"])

    def test_posts_first_seen_long_ago_are_dropped(self):
        self.assertEqual(self._run_with({"2": 31, "3": 121, "4": 119, "5": 121, "6": 121}, submitted=0), ["4"])

    def test_a_post_speeding_up_in_its_first_minutes_is_picked_without_waiting_for_requests(self):
        # Post 1 has no request. At first sight, two hours old, it had 2,000 views and 2 replies; now it has 5,000,000 and 0 more or 300.
        old = {"impression_count": 2_000, "reply_count": 2}
        self.assertIn("1", self._run_with({"1": 5}, 7, {"1": old}))
        self.assertNotIn("1", self._run_with({"1": 2}, 7, {"1": old}))   # too soon to measure
        self.assertNotIn("1", self._run_with({"1": 60}, 7, {"1": old}))  # no longer its first minutes
        flat = {"impression_count": 4_999_990, "reply_count": 300}
        self.assertNotIn("1", self._run_with({"1": 5}, 7, {"1": flat}))

    def test_xs_own_limit_comes_before_ours(self):
        ago = {"3": 1, "4": 10, "5": 20, "6": 90, "2": 5}
        self.assertEqual(self._run_with(ago, 0, quota={"limit": 2, "written": 2, "remaining": 0}), [])
        self.assertEqual(self._run_with(ago, 0, quota={"limit": 50, "written": 0, "remaining": 50}), self._run_with(ago, 0))

    def test_with_few_places_only_a_strong_post_with_a_request_is_picked(self):
        # Posts 1, 3 and 4 may speed up; 1 has no request. 5 and 6 gained requests without speeding up.
        old = {"impression_count": 10, "reply_count": 2}
        minutes, two = {"1": 10, "3": 10, "4": 10, "5": 20, "6": 20}, {"limit": 2, "written": 1, "remaining": 1}
        self.assertEqual(sorted(self._run_with(minutes, 1, {"1": old, "3": old, "4": old}, quota=two)), ["3", "4"])
        self.assertEqual(self._run_with(minutes, 1, {"1": old}, quota=two), [])
        self.assertEqual(self._run_with({**minutes, "4": 50}, 1, {"4": old}, quota=two), [])  # no longer its first minutes

    def test_the_limit_is_read_once_in_a_while_and_a_failed_read_is_not_a_limit(self):
        from unittest.mock import patch
        from cnapi import quota
        answer = {"data": {"can_write_notes": False, "daily_writing_limit": 2, "notes_written_in_past_24_hours": 4, "remaining_quota": 0}}
        with patch.dict(quota._LAST, {"at": None, "quota": None}), patch("cnapi.quota.run_xurl", return_value=answer) as call:
            self.assertEqual(quota.writing_quota(), {"limit": 2, "written": 4, "remaining": 0})
            quota.writing_quota()
            self.assertEqual(call.call_count, 1)
        with patch.dict(quota._LAST, {"at": None, "quota": None}), patch("cnapi.quota.run_xurl", side_effect=OSError):
            self.assertIsNone(quota.writing_quota())

    def test_early_chance_matches_the_fit(self):
        from datetime import datetime, timedelta, timezone
        from selection import early_chance
        now = datetime.now(timezone.utc)
        first = {"ts": (now - timedelta(minutes=6)).isoformat(), "age_h": 2.0, "post_public_metrics": {"impression_count": 20_000, "reply_count": 10}}
        slow = early_chance({"impression_count": 20_500, "reply_count": 10}, 0, first, now)
        fast = early_chance({"impression_count": 26_000, "reply_count": 20}, 1, first, now)
        self.assertLess(slow, 0.05)
        self.assertGreater(fast, 0.2)
        self.assertIsNone(early_chance({}, 1, first, now))

    def _run_with(self, minutes, submitted, counters=None, quota=None):
        from datetime import datetime, timedelta, timezone
        from unittest.mock import patch
        import main
        now = datetime.now(timezone.utc)
        worked, posts = [], {}
        # name: (requests now, impressions of a two-hour-old post)
        for pid, (requests, views) in {"1": (0, 5_000_000), "2": (1, 1_000), "3": (1, 5_000_000), "4": (2, 1_000), "5": (4, 1_000),
                                       "6": (2, 5_000_000)}.items():
            post = _post(f"Official figures announced {pid}", pid=pid)
            post.post.created_at = now - timedelta(hours=2)
            post.post.public_metrics = {"impression_count": views, "quote_count": 0, "reply_count": 300}
            post.note_request_suggestions = ["this number is wrong"] * requests
            posts[pid] = post
        # one request at first sight, so 4 and 6 went from one request to two
        first = {pid: (now - timedelta(minutes=m), {"1": 0.0, "5": 4.0}.get(pid, 1.0)) for pid, m in minutes.items()}
        records = {pid: {"ts": first[pid][0].isoformat(), "age_h": 2.0, "post_public_metrics": c} for pid, c in (counters or {}).items()}
        with patch("main.outcomes.refresh", return_value=[]), \
             patch("main.ledger.all_records", return_value=[]), \
             patch("main.ledger.handled_post_ids", return_value=set()), \
             patch("main.ledger.first_seen", return_value={}), \
             patch("main.ledger.first_seen_records", return_value=records), \
             patch("main.ledger.first_seen_requests", return_value=first), \
             patch("main.ledger.latest_feed_observations", return_value={}), \
             patch("main.ledger.seen_post_ids", return_value=set()), \
             patch("main.ledger.submitted_last_24h", return_value=submitted), \
             patch("main.writing_quota", return_value=quota), \
             patch("main.ledger.record"), \
             patch("main.get_posts_eligible_for_notes", return_value=list(posts.values())), \
             patch("main._worker", side_effect=lambda post, *a, **k: worked.append(post.post.post_id)):
            main.main(num_posts=10, concurrency=1, test_mode=False, daily_cap=10)
        return worked


class FastPasses(unittest.TestCase):
    def test_the_ledger_is_read_once_and_new_lines_are_added(self):
        import json, tempfile
        from pathlib import Path
        from unittest.mock import patch
        import ledger
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"LEDGER_PATH": str(Path(folder) / "ledger.jsonl")}):
            self.assertEqual(ledger.all_records(), [])
            ledger.record("1", "seen", demand=1.0)
            ledger.record("1", "research_completed", validation_trace=[{"stage": "draft"}], pick="early")
            self.assertEqual(ledger.seen_post_ids(), {"1"})
            self.assertNotIn("validation_trace", ledger.all_records()[1])
            self.assertIn("validation_trace", ledger.ledger_path().read_text())
            with patch("ledger.json.loads", side_effect=json.loads) as parse:
                ledger.record("2", "submitted", test_mode=False)
                self.assertEqual(ledger.submitted_last_24h(False), 1)
                self.assertEqual(ledger.handled_post_ids(), {"2"})
                self.assertEqual(parse.call_count, 1)  # only the new line, and only once
            with ledger.ledger_path().open("a") as f:
                f.write('{"decision": "seen", "post_')  # a line another thread has not finished
                f.flush()
                self.assertEqual(len(ledger.all_records()), 3)
                f.write('id": "3"}\n')
            self.assertEqual(ledger.seen_post_ids(), {"1", "3"})
            ledger.ledger_path().write_text("")
            self.assertEqual(ledger.all_records(), [])
            from datetime import datetime, timedelta, timezone
            for hours, decision in ((30, "feed_observed"), (30, "seen"), (2, "feed_observed")):
                ts = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
                with ledger.ledger_path().open("a") as f:
                    f.write(json.dumps({"ts": ts, "post_id": "9", "decision": decision}) + "\n")
            self.assertEqual([r["decision"] for r in ledger.all_records()], ["seen", "feed_observed"])

    def test_a_pass_does_not_wait_for_research_and_does_not_start_a_post_twice(self):
        import tempfile, threading
        from concurrent.futures import ThreadPoolExecutor
        from datetime import datetime, timezone
        from pathlib import Path
        from unittest.mock import patch
        import main
        post = _post("Official figures announced", pid="77")
        post.post.created_at = datetime.now(timezone.utc)
        post.post.public_metrics = {"impression_count": 10, "reply_count": 0}
        post.note_request_suggestions = ["wrong"] * 5
        go, started = threading.Event(), []
        def slow(p, *a, **k):
            started.append(p.post.post_id)
            go.wait(10)
        pool = ThreadPoolExecutor(2)
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"LEDGER_PATH": str(Path(folder) / "ledger.jsonl")}), \
             patch.dict("main._RUNNING", clear=True), patch("main.writing_quota", return_value=None), patch("main.get_posts_eligible_for_notes", return_value=[post]), patch("main._worker", side_effect=slow):
            try:
                for _ in range(3):
                    main.main(num_posts=5, concurrency=2, test_mode=False, daily_cap=10, background=pool)
                self.assertEqual(started, ["77"])
            finally:
                go.set()
                pool.shutdown(wait=True)


class SourceAccess(unittest.TestCase):
    def test_blocked_and_unknown_sources_fail(self):
        from unittest.mock import patch
        for status in (401, 403, 429, 999, 404, None):
            with self.subTest(status=status), patch("note_writer.gates.url_status", return_value=status):
                result = check_note("The official record gives the date. https://example.org/record")
                self.assertFalse(result.ok)
                self.assertIn("https://example.org/record", result.dead_urls)

    def test_get_is_required_even_when_head_would_succeed(self):
        from unittest.mock import patch

        from note_writer import gates
        gates._url_cache.clear()
        with patch("note_writer.gates._fetch_status", return_value=404) as fetch:
            self.assertEqual(gates.url_status("https://example.org/missing"), 404)
            self.assertEqual(fetch.call_args.args[1], "GET")
        gates._url_cache.clear()

    def test_empty_research_cannot_authorize_a_citation(self):
        result = check_note("The official record gives the date. https://example.org/record", check_urls=False, seen_urls=[])
        self.assertFalse(result.ok)

    def test_checked_source_context_supplies_status_and_excerpt(self):
        from unittest.mock import patch

        from note_writer.write_note import _source_context
        with patch("note_writer.write_note.url_status", side_effect=[200, 403]), \
             patch("note_writer.write_note.page_text", return_value="official source text") as page:
            context = _source_context(["https://example.org/record", "https://blocked.org/page"])
        self.assertIn("GET 200", context)
        self.assertIn("GET 403", context)
        self.assertIn("official source text", context)
        page.assert_called_once_with("https://example.org/record")


class SourceRepair(unittest.TestCase):
    def test_blocked_source_is_repaired_with_checked_source_input(self):
        from contextlib import ExitStack
        from unittest.mock import patch

        from note_writer.write_note import research_post_and_write_note

        blocked = "https://blocked.example/story"
        public = "https://public.example/record"
        second = "https://second.example/report"
        initial = {
            "decision": "WRITE NOTE",
            "note_text": "The official record gives the date. " + blocked + " " + second,
            "misleading_tags": ["factual_error"],
            "evidence": [],
            "assumptions": [],
            "_cited_urls": [blocked, public, second],
        }
        repaired = {
            **initial,
            "note_text": "The official record gives the date. " + public + " " + second,
            "evidence": [{"fact": "The official record gives the date.", "url": public,
                          "quote": "The official record gives the date."}],
        }
        status = lambda url: 403 if url == blocked else 200
        with ExitStack() as stack:
            for name, value in {
                "inspect_video": None,
                "_similar_notes_for_prompt": "",
                "reverse_image.search": None,
                "unsupported_specifics": [],
                "claim_opinion_score": 1.0,
                "image_check.check": ([], []),
                "page_text": "The official record gives the date.",
                "critique": {"submit": True},
            }.items():
                stack.enter_context(patch("note_writer.write_note." + name, return_value=value))
            stack.enter_context(patch("note_writer.write_note.url_status", side_effect=status))
            stack.enter_context(patch("note_writer.gates.url_status", side_effect=status))
            model = stack.enter_context(patch(
                "note_writer.write_note.get_grok_search_json_response",
                side_effect=[initial, repaired],
            ))
            result = research_post_and_write_note(_post("The published date is incorrect."))
        self.assertIsNotNone(result.note)
        self.assertIn(public, result.note.note_text)
        repair_input = model.call_args_list[1].args[0]
        self.assertIn("GET 403", repair_input)
        self.assertIn("GET 200", repair_input)
        self.assertIn("The official record gives the date.", repair_input)


class EligiblePagination(unittest.TestCase):
    def test_pages_are_followed_and_posts_deduplicated(self):
        from unittest.mock import patch

        from cnapi.get_api_eligible_posts import get_posts_eligible_for_notes

        a, b = _post("First post", pid="1"), _post("Second post", pid="2")
        with patch("cnapi.get_api_eligible_posts._fetch_posts_eligible_for_notes",
                   side_effect=[{"meta": {"next_token": "next"}}, {"meta": {}}]) as fetch, \
             patch("cnapi.get_api_eligible_posts._parse_posts_eligible_response",
                   side_effect=[[a], [a, b]]):
            posts = get_posts_eligible_for_notes(100, True, max_pages=3)
        self.assertEqual([p.post.post_id for p in posts], ["1", "2"])
        self.assertEqual(fetch.call_args_list[1].args, (100, True, "next"))
        self.assertEqual(fetch.call_count, 2)

    def test_repeated_token_stops_pagination(self):
        from unittest.mock import patch

        from cnapi.get_api_eligible_posts import get_posts_eligible_for_notes

        with patch("cnapi.get_api_eligible_posts._fetch_posts_eligible_for_notes",
                   return_value={"meta": {"next_token": "same"}}) as fetch, \
             patch("cnapi.get_api_eligible_posts._parse_posts_eligible_response", return_value=[]):
            get_posts_eligible_for_notes(max_pages=5)
        self.assertEqual(fetch.call_count, 2)


class EvaluatorRetry(unittest.TestCase):
    def test_only_newly_accepted_test_scores_are_retried(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "LEDGER_PATH": str(Path(directory) / "ledger.jsonl"),
            "TEST_CLAIM_MIN_SCORE": "-1.9",
        }):
            ledger.record("1", "evaluator_skip", error="X's ClaimOpinion evaluator scored this note -1.58", test_mode=True)
            ledger.record("2", "evaluator_skip", error="X's ClaimOpinion evaluator scored this note -2.59", test_mode=True)
            ledger.record("3", "evaluator_skip", error="X's ClaimOpinion evaluator scored this note -1.58", test_mode=False)
            ledger.record("4", "submitted", test_mode=True)
            self.assertEqual(ledger.handled_post_ids(), {"2", "3", "4"})
            with patch.dict(os.environ, {"TEST_CLAIM_MIN_SCORE": "0"}):
                self.assertEqual(ledger.handled_post_ids(), {"1", "2", "3", "4"})


class SubmissionReservation(unittest.TestCase):
    def test_reserved_target_blocks_api_submission(self):
        from unittest.mock import patch

        from data_models import MisleadingTag, NoteResult, ProposedMisleadingNote
        import main

        post = _post("The official record gives another date.")
        result = NoteResult(
            post=post,
            note=ProposedMisleadingNote(
                post_id=post.post.post_id,
                note_text="The official record gives another date. https://example.org/record",
                misleading_tags=[MisleadingTag("factual_error")],
            ),
        )
        with patch("main.research_post_and_write_note", return_value=result), \
             patch("main.ledger.record"), patch("main.submit_note") as submit:
            main._worker(post, test_mode=True, submit_guard=lambda: False)
        submit.assert_not_called()


class PostFull(unittest.TestCase):
    def test_full_post_is_tried_once_and_never_researched_again(self):
        import main

        self.assertIn("post_full", ledger.FINAL_DECISIONS)
        from data_models import NoteResult, ProposedMisleadingNote

        post = _post("The official record gives another date.")
        result = NoteResult(post=post, note=ProposedMisleadingNote(
            post_id=post.post.post_id, note_text="Another date.\n\nhttps://example.org/record", misleading_tags=[]))
        with patch("main.prefilter_reason", return_value=None), \
             patch("main.research_post_and_write_note", return_value=result), \
             patch("main._xurl_error_details", return_value="Failed to create a note. The " + main.POST_FULL + "."), \
             patch("main.ledger.record") as record, patch("main.submit_note", side_effect=RuntimeError) as submit:
            main._worker(post, test_mode=False)
        self.assertEqual(submit.call_count, 1)
        self.assertEqual(record.call_args.args[:2], (post.post.post_id, "post_full"))


class UnreadableAnswer(unittest.TestCase):
    def test_an_empty_answer_is_asked_again_once(self):
        from agent import backend

        chat = MagicMock(side_effect=[{"content": ""}, {"content": '{"a": 1}'}])
        self.assertEqual(backend.search_json_response("p", {}, search=False, chat=chat)["a"], 1)
        chat = MagicMock(side_effect=[{"content": ""}] * 3)
        with self.assertRaises(json.JSONDecodeError):
            backend.search_json_response("p", {}, search=False, chat=chat)
        self.assertEqual(chat.call_count, 2)


class SourceSites(unittest.TestCase):
    def test_post_link_and_same_site_do_not_count_as_a_second_site(self):
        from note_writer.gates import banned_url, source_sites
        self.assertEqual(len(source_sites("Fact. https://a.com/x https://www.a.com/y https://x.com/u/status/123", "123")), 1)
        self.assertEqual(len(source_sites("Fact. https://a.com/x https://b.org/y", "123")), 2)
        self.assertTrue(banned_url("https://x.com/i/trending/2130000000000000000"))
        self.assertFalse(banned_url("https://x.com/user/status/2130000000000000000"))
