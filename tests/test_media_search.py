"""Media query construction, multi-frame retrieval and per-frame budget accounting."""
import base64
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from data_models import Media, Post, PostWithContext
from note_writer import reverse_image
from note_writer.media_search import describe_plan, query_plan
from note_writer.video import VideoInfo


def sample(media=True):
    return PostWithContext(post=Post(post_id='1', author_id='a', created_at='2026-11-28T00:00:00Z',
        text="Anthony Russo says 'Still Kneading the Dough' in the edit.",
        media=[Media(media_key='m', media_type='video', preview_image_url='https://example.org/thumb.jpg')] if media else []))


def frame(value):
    return 'data:image/jpeg;base64,' + base64.b64encode(value).decode()


class MediaSearch(unittest.TestCase):
    def test_quote_spelling_and_transcript_supply_separate_search_routes(self):
        plan = query_plan(sample(), VideoInfo(transcript="We're still needing the dough. The edit continues every day."))
        queries = [q['query'] for q in plan]
        self.assertIn('"Still Kneading the Dough"', queries)
        self.assertTrue(any('site:youtube.com/watch' in q for q in queries))
        self.assertIn('Anthony Russo "Still Kneading the Dough"', queries)
        self.assertTrue(any(q.endswith('before:2026-11-28') for q in queries))
        self.assertTrue(any(q['basis'] == 'machine_transcript' for q in plan))
        self.assertLessEqual(len(plan), 9)
        description = describe_plan(plan)
        self.assertIn('not executed search results', description)
        self.assertIn('Keep publication date separate', description)
        self.assertEqual(query_plan(sample(False)), [])

    def test_two_video_moments_replace_thumbnail_and_merge_pages(self):
        frames = [frame(b'first'), frame(b'second'), frame(b'third'), frame(b'fourth')]
        web1 = {'pagesWithMatchingImages': [{'url': 'https://example.org/source', 'partialMatchingImages': [{}]}]}
        web2 = {'pagesWithMatchingImages': [{'url': 'https://example.org/source', 'fullMatchingImages': [{}]}]}
        with patch.dict('os.environ', {'GOOGLE_VISION_API_KEY': 'test'}), \
             patch.object(reverse_image, 'within_budget', return_value=True), \
             patch.object(reverse_image.ledger, 'record') as record, \
             patch.object(reverse_image, 'web_detect', side_effect=[web1, web2]) as detect, \
             patch.object(reverse_image.requests, 'get') as get:
            result = reverse_image.search(sample(), frames)
        get.assert_not_called()
        self.assertEqual([c.args[0] for c in detect.call_args_list], [b'first', b'third'])
        self.assertEqual(record.call_count, 2)
        self.assertEqual(len(result['pages']), 1)
        self.assertTrue(result['pages'][0]['full'])
        self.assertEqual(result['pages'][0]['matched_frame_indices'], [0, 2])
        self.assertEqual(result['searched_images'], 2)

    def test_budget_is_rechecked_before_each_api_call(self):
        with patch.dict('os.environ', {'GOOGLE_VISION_API_KEY': 'test'}), \
             patch.object(reverse_image, 'within_budget', side_effect=[True, True, False]), \
             patch.object(reverse_image.ledger, 'record') as record, \
             patch.object(reverse_image, 'web_detect', return_value={}) as detect:
            reverse_image.search(sample(), [frame(b'one'), frame(b'two')])
        self.assertEqual(detect.call_count, 1)
        self.assertEqual(record.call_count, 1)

    def test_duplicate_frames_use_one_reverse_search(self):
        with patch.dict('os.environ', {'GOOGLE_VISION_API_KEY': 'test'}), \
             patch.object(reverse_image, 'within_budget', return_value=True), \
             patch.object(reverse_image.ledger, 'record'), \
             patch.object(reverse_image, 'web_detect', return_value={}) as detect:
            reverse_image.search(sample(), [frame(b'same'), frame(b'same')])
        self.assertEqual(detect.call_count, 1)


if __name__ == '__main__':
    unittest.main()
