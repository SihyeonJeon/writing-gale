"""Rank eligible candidates: freshness and how recently the post reached our feed, times note requests.

Spread (engagement change between feed observations) only breaks ties. Topic, media and checkability
are computed and logged for later fits (tools/fit_selection.py) and do not move the score.
"""

import math
import re
from datetime import datetime, timezone
from typing import Dict, List, Tuple

from data_models import PostWithContext

# Share of notes that became Helpful, by the post's age when the note was written, relative to the best
# band (191,269 English notes, public data of 2026-11-28: 0-1h 9.7%, 1-2h 11.6%, 2-4h 12.2%, 4-8h 11.5%,
# 8-12h 10.1%, 12-24h 8.2%, 24h+ 7.2%). Age costs a third of the rate, not most of it.
FRESH_BY_AGE_H = [(1, 0.80), (2, 0.95), (8, 1.00), (12, 0.83), (24, 0.67)]
FRESH_OLDEST = 0.59


def fresh_weight(age_h: float) -> float:
    return next((w for limit, w in FRESH_BY_AGE_H if age_h < limit), FRESH_OLDEST)


# How soon a note follows a post's entry into the feed. Public data (posts created 2026-06..11): notes written
# within 15 minutes of entry were rated Helpful 21.8% of the time, 15-60 minutes 16.3%, 1-3 hours 10.0%, after 12
# hours 4.2% (3-12 hours taken between the two). The weight is that rate relative to the first bucket.
ARRIVAL_BY_FEED_H = [(0.25, 1.0), (1.0, 0.75), (3.0, 0.46), (12.0, 0.30)]
ARRIVAL_OLDEST = 0.19
MEDIA_BOOST = 1.5

# Topic multipliers from public-data CRH rates of notes mentioning each topic (base ~11.4%):
# AI-generated 20.3%, satire/parody 15.7%; Israel/Gaza 6.8%, elections 7.1%, immigration 8.0%.
TOPIC_WEIGHTS = [
    (re.compile(r"\bAI\b|\bdeepfake|\bgenerated\b|\bsatir|\bparody", re.I), 1.4),
    (re.compile(r"\bIsrael|\bGaza|\bPalestin|\bHamas\b|\bZionis|\bIDF\b", re.I), 0.6),
    (re.compile(r"\belection|\bballot|\bvoter fraud|\brigged\b", re.I), 0.6),
    (re.compile(r"\bimmigra|\bmigrant|\bdeport|\billegals?\b", re.I), 0.7),
    # Existing topic coefficient; retained while growth measurements accumulate.
    (re.compile(r"\bgenocid|\bmassacre|\bholocaust|\bslavery\b|\bcoloni[sz]|\bwar crimes?\b|\bethnic cleansing", re.I), 0.5),
]


_STRIP_RE = re.compile(r"https?://\S+|@\w+|#\w+")


def prefilter_reason(pwc: PostWithContext) -> str:
    """Cheap rule-based skip before any LLM call; '' means research the post.
    Deliberately conservative: a wrongly skipped post costs a possible helpful note."""
    texts = [pwc.post.text or ""]
    if pwc.quoted_post:
        texts.append(pwc.quoted_post.text or "")
    stripped = _STRIP_RE.sub(" ", " ".join(texts))
    has_media = bool(pwc.post.media) or bool(pwc.quoted_post and pwc.quoted_post.media)
    # Character count too, so languages written without spaces (Japanese, Chinese) aren't skipped.
    if not has_media and len(stripped.split()) < 4 and len("".join(stripped.split())) < 20:
        return "no media and almost no text, nothing to fact-check"
    return ""


# First guesses, to be re-fit on our own results: replies and first-person stories are mostly opinion or
# unverifiable; figures, attributions and "breaking"-style framing are what notes usually correct.
_ANECDOTE_RE = re.compile(r"\b(I|my|me|we|our)\b")
_CLAIM_RE = re.compile(
    r"\d{2,}|%|\bbreaking\b|\bconfirmed\b|\bannounced?\b|\breport(?:s|ed|edly)?\b|\bleaked\b|\bofficial"
    r"|\bstudy\b|\bdata\b|\bvideo\b|\bphoto\b|\bfootage\b|\bshows?\b|\bsaid\b|\baccording to\b",
    re.I,
)


def checkable_weight(pwc: PostWithContext) -> float:
    text = pwc.post.text or ""
    w = 1.0
    if _CLAIM_RE.search(text):
        w *= 1.3
    if pwc.in_reply_to_post is not None or text.lstrip().startswith("@"):
        w *= 0.7
    if len(_ANECDOTE_RE.findall(text)) >= 3 and not pwc.post.media:
        w *= 0.6
    return w


def topic_weight(text: str) -> float:
    w = 1.0
    for rx, mult in TOPIC_WEIGHTS:
        if rx.search(text):
            w *= mult
    return w


def _age_hours(pwc: PostWithContext, now: datetime) -> float:
    return max(0.0, (now - pwc.post.created_at).total_seconds() / 3600)


# Share of notes rated Helpful by note language, relative to English, in the public notes of Nov 1 - Dec 11 2026
# (en 7.4% of 93,824; ar 4.5% of 3,562; hi 2.0% of 353). Other languages with 2,000+ notes were within 7.4-10.7%.
LANG_RATE = {"ar": 0.61, "hi": 0.27}


def score_post(
    pwc: PostWithContext, now: datetime | None = None, first_seen: datetime | None = None,
    previous_observation: dict | None = None,
) -> Tuple[float, Dict[str, float]]:
    """`first_seen` is when the post first appeared in our feed; None means it is new right now."""
    now = now or datetime.now(timezone.utc)
    age = _age_hours(pwc, now)
    in_feed_h = max(0.0, (now - first_seen).total_seconds() / 3600) if first_seen else 0.0
    m = pwc.post.public_metrics or {}
    engagement = (
        m.get("like_count", 0)
        + 2 * m.get("retweet_count", 0)
        + 2 * m.get("quote_count", 0)
        + m.get("reply_count", 0)
    )
    velocity = engagement / max(age, 0.5)
    growth = recent_growth(m, previous_observation, now)
    if growth:
        # Preserve the existing engagement weights, using the observed interval instead of
        # diluting a new burst over the post's entire age.
        velocity = growth["recent_engagement_per_h"]
    has_media = bool(pwc.post.media) or bool(pwc.quoted_post and pwc.quoted_post.media)
    requests = len(pwc.note_request_suggestions) + sum(
        int(link.get("count", 1) or 1) for link in pwc.suggested_source_links_with_counts
    )

    parts = {
        "fresh": fresh_weight(age),
        "spread": math.log10(1 + velocity),
        "demand": math.log2(1 + requests),
        "media": MEDIA_BOOST if has_media else 1.0,
        "topic": topic_weight(" ".join(t for t in [pwc.post.text, pwc.quoted_post.text if pwc.quoted_post else ""] if t)),
    }
    parts["checkable"] = checkable_weight(pwc)
    parts["request_notes"] = float(len(pwc.note_request_suggestions))  # logged separately for later fits
    parts["request_links"] = float(len(pwc.suggested_source_links_with_counts))
    parts["lang_rate"] = LANG_RATE.get(pwc.post.lang, 1.0)
    parts["arrival"] = next((w for limit, w in ARRIVAL_BY_FEED_H if in_feed_h < limit), ARRIVAL_OLDEST)
    # Topic, media and checkability did not separate posts (AUC about 0.5); they stay in the log for later fits.
    # Requests, quotes per hour and X's 24h view projection (xai-org/x-algorithm home-mixer/util/popular_posts.rs),
    # each standardised with the mean and scale fitted on Dec 9-11 feed posts (fit_selection run 49502903218).
    # On the later Dec 11-12 posts this sum ranked Helpful-noted posts at AUC 0.640 with 2.21x the base rate in the
    # top tenth, against AUC 0.589 and 1.01x for the previous score. Spread only breaks ties.
    lg = lambda v: math.log10(1 + max(0.0, v))
    q_h = lg(m.get("quote_count", 0) / max(age, 0.5))
    views_24h = lg(m.get("impression_count", 0) * (1 - 2 ** (-24 / 8)) / (1 - 2 ** (-max(age, 0.5) / 8)))
    z = (parts["demand"] - 1.563) / 1.358 + (q_h - 0.548) / 0.468 + (views_24h - 5.645) / 0.640
    parts["quotes_per_h"], parts["views_24h"], parts["z"] = q_h, views_24h, z
    score = parts["fresh"] * parts["arrival"] * parts["lang_rate"] * math.exp(0.5 * z) * (1 + 0.001 * parts["spread"])
    parts["age_h"] = round(age, 2)
    parts["in_feed_h"] = round(in_feed_h, 2)
    parts["velocity"] = round(velocity, 1)
    parts["recent_velocity_used"] = float(bool(growth))
    parts.update(growth)
    return score, parts


def recent_growth(metrics: dict, previous: dict | None, now: datetime) -> Dict[str, float]:
    """Measure changes across 1–60 minutes. Missing/reset counters are not zero growth."""
    if not previous:
        return {}
    try:
        elapsed = (now - datetime.fromisoformat(previous["ts"])).total_seconds()
    except (KeyError, ValueError, TypeError):
        return {}
    if not 60 <= elapsed <= 3600:
        return {}
    old = previous.get("post_public_metrics") or {}
    weights = {"like_count": 1, "retweet_count": 2, "quote_count": 2, "reply_count": 1}
    # Keep the same set of counters in both snapshots and the lifetime fallback.
    if any(k not in old or k not in metrics for k in weights):
        return {}
    if any(metrics[k] < old[k] for k in weights):
        return {}
    hours = elapsed / 3600
    growth = {"growth_window_s": elapsed}
    for key in [*weights, "impression_count"]:
        if key in old and key in metrics and metrics[key] >= old[key]:
            growth["recent_" + key.removesuffix("_count") + "_per_h"] = (metrics[key] - old[key]) / hours
    growth["recent_engagement_per_h"] = sum(weights[k] * (metrics[k] - old[k]) for k in weights) / hours
    return growth


# What a post's first minutes in our feed say about it: requests now, views per hour since first sight, how that compares
# with the post's own pace before it (log10 ratio), and replies per hour since first sight. Logistic fit on 1,057 feed
# posts of Dec 9-18 seen 5, 10 and 30 minutes after first sight, 118 of them with a Helpful note. AUC at 5 minutes 0.77 on
# days held out and 0.75 when trained on earlier days only; from first sight alone 0.64, and requests alone 0.60
# (tools/check_first_minutes.py).
EARLY = ((0.543, 0.7237, 0.4176), (4.5405, 0.6605, 0.2031), (0.1846, 0.3288, 0.5915), (1.2554, 0.8056, 0.575))  # mean, scale, weight
EARLY_INTERCEPT = -2.5199


def early_chance(metrics: dict, requests: float, first: dict, now: datetime) -> float | None:
    """Chance that the post will carry a Helpful note, from what changed since our first `seen` record of it."""
    try:
        hours = (now - datetime.fromisoformat(first["ts"])).total_seconds() / 3600
        old, age0 = first.get("post_public_metrics") or {}, max(float(first.get("age_h") or 0.5), 0.25)
        views0, views, replies0, replies = old["impression_count"], metrics["impression_count"], old["reply_count"], metrics["reply_count"]
    except (KeyError, ValueError, TypeError):
        return None
    if hours <= 0:
        return None
    lg = lambda v: math.log10(1 + max(0.0, v))
    pace = lg((views - views0) / hours)
    x = (math.log2(1 + max(0.0, requests)), pace, pace - lg(views0 / age0), lg((replies - replies0) / hours))
    z = EARLY_INTERCEPT + sum(w * (v - mean) / scale for v, (mean, scale, w) in zip(x, EARLY))
    return 1 / (1 + math.exp(-z))


def rank_posts(
    posts: List[PostWithContext], skip_sensitive: bool = True, first_seen: Dict[str, datetime] | None = None,
    observations: dict[str, dict] | None = None,
) -> List[Tuple[PostWithContext, float, Dict[str, float]]]:
    now = datetime.now(timezone.utc)
    ranked = []
    for p in posts:
        if skip_sensitive and p.post.possibly_sensitive:
            continue
        s, parts = score_post(p, now, (first_seen or {}).get(str(p.post.post_id)),
                              (observations or {}).get(str(p.post.post_id)))
        ranked.append((p, s, parts))
    # Fresh posts first. The feed holds posts for days (2026-12-12: 720 of 900 older than 48 hours), and
    # notes written on older posts become Helpful less often (rates above; X's guidance for note writers is under
    # 8 hours). Older posts are reached only when no fresher one is left.
    ranked.sort(key=lambda t: (age_band(t[2]["age_h"]), -t[1]))
    return ranked


def age_band(age_h: float) -> int:
    return 0 if age_h < 8 else 1 if age_h < 24 else 2
