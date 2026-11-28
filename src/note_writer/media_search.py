"""Construct reproducible media-origin search leads without an extra model call."""
import re
from data_models import PostWithContext
from note_writer.video import VideoInfo


def _phrase(text: str, tail: bool = False) -> str:
    words = re.findall(r"[\w’'-]+", text, re.UNICODE)
    return ' '.join(words[-12:] if tail else words[:12]) if len(words) >= 4 else ''


def query_plan(pwc: PostWithContext, video: VideoInfo | None = None, image_hits: dict | None = None) -> list[dict]:
    if not any(p and p.media for p in [pwc.post, pwc.quoted_post, pwc.in_reply_to_post]):
        return []
    phrases = []
    text = pwc.post.text
    name = re.search(r'\b[A-Z][a-z]+\s+[A-Z][a-z]+\b', text)
    context = (name[0] + ' ') if name else ''
    # The post's quoted spelling is a second lead when transcription changes a word.
    for match in re.finditer(r'"([^"\n]{15,160})"|“([^”\n]{15,160})”|(?<!\w)\x27([^\x27\n]{15,120})\x27(?!\w)', text):
        phrase = _phrase(next(g for g in match.groups() if g))
        if phrase:
            phrases.append((phrase, 'quoted_post_text'))
    if video and video.transcript:
        sentences = re.split(r'[.!?]\s+', video.transcript)
        anchors = set(re.findall(r'\w+', ' '.join(p for p, _ in phrases).lower())) - {'the', 'and', 'with', 'from', 'that', 'this'}
        # Prefer the spoken variant of a quoted phrase over generic interview introductions.
        sentences.sort(key=lambda s: -len(anchors & set(re.findall(r'\w+', s.lower()))))
        for sentence in sentences:
            phrase = _phrase(sentence.strip(), tail=True)
            if phrase:
                phrases.append((phrase, 'machine_transcript'))
                if sum(b == 'machine_transcript' for _, b in phrases) == 2:
                    break
    queries = []
    seen = set()
    for phrase, basis in phrases:
        if phrase.lower() in seen:
            continue
        seen.add(phrase.lower())
        quoted = '"' + phrase + '"'
        queries.extend([
            {'channel': 'web', 'query': context + quoted, 'basis': basis},
            {'channel': 'web', 'query': 'site:youtube.com/watch ' + context + quoted, 'basis': basis},
            {'channel': 'x', 'query': quoted, 'basis': basis},
        ])
        if len(seen) == 2:
            break
    if phrases:
        # Date restriction is a retrieval experiment, not proof of filming date or originality.
        queries.append({'channel': 'web', 'query': context + '"' + phrases[0][0] + '" before:' + pwc.post.created_at.date().isoformat(),
                        'basis': 'search_for_earlier_publication'})
    for entity in (image_hits or {}).get('entities', [])[:2]:
        queries.append({'channel': 'web', 'query': str(entity) + ' original video', 'basis': 'reverse_image_entity'})
    if not queries:
        anchor = _phrase(re.sub(r'https?://\S+|@\w+|#\w+', ' ', text))
        if anchor:
            queries.append({'channel': 'web', 'query': anchor + ' original video', 'basis': 'post_claim_lead'})
    return queries[:9]


def describe_plan(queries: list[dict]) -> str:
    if not queries:
        return ''
    lines = [
        '\nMedia-origin research plan. These are planned queries, not executed search results.',
        'Use web_search and x_search on the useful routes below in the existing research call.',
        'Quoted post text, machine transcripts and reverse-search labels are unverified search leads.',
        'Read the supplied frames for distinctive visible text, watermark, logo, person and location cues;',
        'search those cues with a short spoken phrase. If an exact transcript search misses, try the',
        "post's alternative spelling, then remove quotation marks and use the distinctive words.",
    ]
    lines += [f"- {q['channel']} | {q['query']} | lead: {q['basis']}" for q in queries]
    lines += [
        'Open candidate uploads and publisher pages. Trace reposts back to the credited uploader.',
        'For a claimed matching recording, verify at least two distinctive visual details or a matching',
        'spoken passage and visible setting. A matching thumbnail alone is not the full-video match.',
        'Verify the displayed publication date on the candidate page. Keep publication date separate',
        'from filming date. Search ranking and the earliest result found do not establish the creator.',
        'A recorded older upload establishes prior circulation, not automatically the first upload.',
        'Document the specific match and date in the evidence ledger, using the actual supporting source.',
    ]
    return '\n'.join(lines) + '\n'
