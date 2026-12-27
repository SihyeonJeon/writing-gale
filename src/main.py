import argparse
from datetime import datetime, timezone
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List

from cnapi.get_api_eligible_posts import get_posts_eligible_for_notes
from cnapi.quota import writing_quota
from cnapi.submit_note import submit_note
from data_models import NoteResult, Post, PostWithContext
import dispatch
import dotenv
import ledger
import outcomes
from selection import early_chance, rank_posts
from note_writer.llm_util import USAGE
from note_writer.write_note import research_post_and_write_note
from selection import prefilter_reason

# Public CI logs: set LOG_POST_TEXT=0 to keep post text out of them (post id, decision and note still print).
VERBOSE = os.getenv("LOG_POST_TEXT", "1") != "0"


def _xurl_error_details(exc: Exception) -> str:
    """xurl prints the X API's error response to stdout; surface it instead of a bare exit code."""
    if isinstance(exc, subprocess.CalledProcessError):
        return ((exc.stdout or "") + (exc.stderr or "")).strip() or str(exc)
    return str(exc)


def _check_setup() -> None:
    """Fail early, with a clear message, on the most common setup problems."""
    if os.getenv("LLM_BACKEND", "qwen") == "qwen":
        if not (os.getenv("QWEN_BASE_URL") and os.getenv("QWEN_MODEL")):
            sys.exit("LLM_BACKEND=qwen needs QWEN_BASE_URL and QWEN_MODEL (an OpenAI-compatible endpoint).")
    elif not os.getenv("XAI_API_KEY"):
        sys.exit("XAI_API_KEY is not set. Copy .env.example to .env and fill in your xAI API key.")
    if shutil.which("xurl") is None:
        sys.exit("xurl is not installed, or its folder is not on your PATH. See step A.1 of the README.")


# X caps how many API-written notes one post can hold; once full, no later try can succeed.
POST_FULL = "number of AI API notes on this post has reached limit"


def _worker(
    post_with_context: PostWithContext,
    dry_run: bool = False,
    test_mode: bool = True,
    submit_guard: Callable[[], bool] | None = None,
):
    """
    Fetch and try to write and submit a note for one post.
    If `dry_run` is True, do not submit notes to the API, just print them to the console.
    """
    reason = prefilter_reason(post_with_context)
    if reason:
        ledger.record(post_with_context.post.post_id, "prefilter_skip", reason=reason, test_mode=test_mode)
        print(f"Post {post_with_context.post.post_id}: skipped before research ({reason})")
        return
    note_result: NoteResult = research_post_and_write_note(post_with_context)
    if note_result.error and "web search is unavailable" in note_result.error:
        print(f"Post {post_with_context.post.post_id}: {note_result.error}")
        ledger.record(post_with_context.post.post_id, "error", error=note_result.error[:500], test_mode=test_mode)
        return "search_down"
    if note_result.validation_trace:
        ledger.record(
            post_with_context.post.post_id, "research_completed", test_mode=test_mode,
            validation_trace=note_result.validation_trace, **_PICKED.get(str(post_with_context.post.post_id), {}),
        )

    log_strings: List[str] = ["-" * 20, f"Post: {post_with_context.post.post_id}", "-" * 20]
    if note_result.context_description is not None and VERBOSE:
        log_strings.append(
            f"\n*POST TEXT AND ANY QUOTED OR REPLIED-TO POST:*\n{note_result.context_description}\n"
        )
    if note_result.error is not None:
        log_strings.append(f"\n*ERROR:* {note_result.error}")
    if note_result.refusal:
        log_strings.append(f"\n*REFUSAL:* {note_result.refusal}")
    if note_result.note:
        log_strings.append(f"\n*NOTE:*\n  {note_result.note.note_text}\n")
        log_strings.append(
            f"\n*MISLEADING TAGS:*\n  {[tag.value for tag in note_result.note.misleading_tags]}\n"
        )

    post_id = post_with_context.post.post_id
    note_text = note_result.note.note_text if note_result.note else None
    tags = [t.value for t in note_result.note.misleading_tags] if note_result.note else None
    if note_result.refusal and note_result.refusal.startswith("CRITIC_SKIP"):
        ledger.record(post_id, "critic_skip", detail=note_result.refusal[:2000], test_mode=test_mode)
    elif note_result.refusal:
        ledger.record(post_id, note_result.refusal, test_mode=test_mode)
    elif note_result.error:
        decision = "gate_failed" if note_result.error.startswith("GATE_FAILED") else "error"
        if "ClaimOpinion evaluator scored" in note_result.error:
            decision = "evaluator_skip"
        ledger.record(post_id, decision, error=note_result.error[:2000], test_mode=test_mode)
    elif note_result.note is not None and dry_run:
        ledger.record(post_id, "dry_run", note_text=note_text, misleading_tags=tags, gate_warnings=note_result.gate_warnings, test_mode=test_mode)

    if note_result.note is not None and not dry_run:
        if submit_guard is not None and not submit_guard():
            ledger.record(post_id, "target_skip", note_text=note_text, test_mode=test_mode)
            print("".join(log_strings) + "\nNo place left for this note (test target or daily cap); skipping submission.")
            return
        try:
            try:
                response = submit_note(note=note_result.note, test_mode=test_mode, verbose_if_failed=False)
            except Exception as first:
                # If the API objects to the line breaks before the links, the research is already paid
                # for: send the same note on one line instead of losing it.
                if any(t in _xurl_error_details(first) for t in ("already created a note", POST_FULL)) or "\n" not in note_result.note.note_text:
                    raise
                log_strings.append(f"\n*RETRYING ON ONE LINE* after: {_xurl_error_details(first)[:300]}\n")
                note_result.note.note_text = " ".join(note_result.note.note_text.split())
                note_text = note_result.note.note_text
                response = submit_note(note=note_result.note, test_mode=test_mode, verbose_if_failed=False)
            data = response.get("data", {})
            note_id = data.get("id") or data.get("note_id")
            log_strings.append(f"\n*SUCCESSFULLY SUBMITTED NOTE*\nNote ID: {note_id}\n")
            ledger.record(post_id, "submitted", note_id=note_id, note_text=note_text, misleading_tags=tags, gate_warnings=note_result.gate_warnings, test_mode=test_mode)
        except Exception as e:
            details = _xurl_error_details(e)
            log_strings.append(
                "\n*ERROR SUBMITTING NOTE* (if it says a note already exists, we already wrote a note "
                f"on this post; moving on):\n{details}\n"
            )
            decision = "duplicate" if "already created a note" in details else "submit_error"
            if POST_FULL in details:
                decision = "post_full"
            quota = "daily limit for writing notes" in details  # X's own limit, which moves with our results
            ledger.record(post_id, "quota_reached" if quota else decision, error=details[:2000], note_text=note_text, misleading_tags=tags, test_mode=test_mode)
            if quota:
                print("".join(log_strings) + "\n")
                return "search_down"  # stop starting posts: further notes could not be submitted either
    print("".join(log_strings) + "\n")


_PICKED: dict = {}  # why each post of this run was picked, kept with its research record
_OBSERVED: dict = {}
OBSERVE_EVERY_S = 240

# Research in a loop runs beside the feed reads: a post that speeds up while another is being researched is picked
# within a minute instead of after it.
_RUNNING: dict = {}  # post id -> the research in progress
_ACCOUNTED = {"calls": 0, "usd": 0.0}  # model use already written to the ledger


def _spend_since_last_summary() -> dict:
    use = {"llm_calls": USAGE["calls"] - _ACCOUNTED["calls"], "llm_usd": round(USAGE["usd"] - _ACCOUNTED["usd"], 4)}
    _ACCOUNTED.update(calls=USAGE["calls"], usd=USAGE["usd"])
    return use


def _guarded(run_one: Callable, post: PostWithContext) -> None:
    try:
        run_one(post)
    except Exception as e:  # nobody waits for the result, so say what happened
        print(f"Post {post.post.post_id}: research failed: {type(e).__name__}: {str(e)[:300]}")
        ledger.record(post.post.post_id, "error", error=f"{type(e).__name__}: {e}"[:500])


def main(
    num_posts: int = 10,
    fetch: int = 50,
    dry_run: bool = False,
    concurrency: int = 1,
    test_mode: bool = True,
    max_usd: float = 0.0,
    daily_cap: int = 0,
    daily_usd: float = 0.0,
    hourly_usd: float = 0.0,
    observe: bool = False,
    background: ThreadPoolExecutor | None = None,
):
    """
    Get up to `num_posts` recent posts eligible for notes and write notes for them.
    If `dry_run` is True, do not submit notes to the API, just print them to the console.
    `max_usd` stops starting new posts once this run's xAI spend reaches it (0 = no limit).
    `daily_cap` stops once this many notes were submitted in the last 24h (0 = no limit).
    `daily_usd` caps xAI spend over the last 24h across runs (0 = no limit).
    `hourly_usd` caps xAI spend over the last hour, so frequent runs spread the daily budget over the
    day instead of using it up in a few hours (0 = no limit).
    `background` runs the research and returns at once; posts in progress stay out of later passes until done.
    """
    for pid in [k for k, f in _RUNNING.items() if f.done()]:
        del _RUNNING[pid]
    test_target = int(os.getenv("TEST_NOTE_TARGET") or 0)
    remaining_target = None
    usd0, calls0 = USAGE["usd"], USAGE["calls"]  # one process may run several passes (--loop-minutes)
    if test_mode and test_target and not dry_run and not observe:
        # Refresh from X before spending, and include local submissions while X catches up.
        notes = outcomes.refresh(include_live=False)
        submitted_ids = {str(n["id"]) for n in notes}
        submitted_ids.update(
            str(r["note_id"]) for r in ledger.all_records()
            if r.get("decision") == "submitted" and r.get("test_mode", True) and r.get("note_id")
        )
        remaining_target = max(test_target - len(submitted_ids), 0)
        print(f"Test note target {test_target}: {len(submitted_ids)} submitted, {remaining_target} left")
        if not remaining_target:
            ledger.record("-", "run_summary", processed=0, reason="test note target reached", test_mode=True)
            print("Test note target reached. Waiting for admission review.")
            return

    # A reached limit stops research, not the feed read: the feed is still fetched and logged (no LLM
    # cost) so we keep knowing when each post first appeared.
    pause = "observe mode: the feed is read and logged, nothing is researched" if observe else ""
    if hourly_usd:
        spent_1h = ledger.usd_last_hours(1)
        print(f"Hourly budget ${hourly_usd:.2f}: ${spent_1h:.2f} spent in the last hour")
        if spent_1h >= hourly_usd:
            pause = "hourly budget reached"
    if daily_usd:
        spent = ledger.usd_last_24h()
        print(f"Daily budget ${daily_usd:.2f}: ${spent:.2f} spent in the last 24h")
        if spent >= daily_usd:
            pause = "daily budget reached"
        else:
            max_usd = min(max_usd, daily_usd - spent) if max_usd else daily_usd - spent
    # X lowers the limit when notes are rated Not Helpful. Without a free place a finished note is refused, so go by X's figure.
    quota = None if test_mode or dry_run or observe else writing_quota()
    few_places = bool(quota) and quota["limit"] < (daily_cap or 10)  # below what we would send: only the strongest posts
    if quota:
        daily_cap = min(daily_cap, quota["limit"]) if daily_cap else quota["limit"]
        print(f"X's limit: {quota['limit']} notes a day, {quota['written']} written in 24h, {quota['remaining']} left")
    if daily_cap and not dry_run:
        done_24h = ledger.submitted_last_24h(test_mode=test_mode)
        remaining = daily_cap - done_24h
        print(f"Daily cap {daily_cap}: {done_24h} submitted in the last 24h, {max(remaining, 0)} left")
        if remaining <= 0:
            pause = "daily cap reached"
        # Most researched posts end without a note, so research a few more than the notes left.
        num_posts = min(num_posts, max(remaining, 0) * 3)
    if quota and quota["remaining"] <= 0:
        pause = "X's daily note limit is reached"
    if not pause and not quota and not dry_run and any(r.get("decision") == "quota_reached" for r in ledger.records_since(1)):
        pause = "X's daily note limit was reached within the last hour"
    if pause:
        num_posts = 0

    print(f"Getting up to {num_posts} recent posts eligible for notes (test_mode={test_mode})")
    try:
        eligible_posts: List[PostWithContext] = get_posts_eligible_for_notes(
            max_results=max(fetch, num_posts, 1), test_mode=test_mode,
            max_pages=max(1, min(int(os.getenv("FEED_PAGES") or 1), 10)),
        )
    except subprocess.CalledProcessError as e:
        sys.exit(
            "Could not fetch posts eligible for notes. The X API said:\n"
            f"{_xurl_error_details(e)}\n\n"
            "Check that xurl is logged in (`xurl auth status`, README step A.1), that your account is "
            "enrolled as an AI Note Writer (README step 2.2), and that your app has Read and write "
            "permissions (README step 2.1)."
        )
    print(f"Found {len(eligible_posts)} recent posts eligible for notes")
    # In dry-run mode, posts already dry-run are skipped too, so a scheduled dry run doesn't pay twice.
    handled = ledger.handled_post_ids(include_dry_run=dry_run)
    skipped = [p for p in eligible_posts if p.post.post_id in handled]
    eligible_posts = [p for p in eligible_posts if p.post.post_id not in handled]
    # Rank by freshness, spread, demand and media (see selection.py) and keep the top num_posts.
    ranked = rank_posts(eligible_posts, first_seen=ledger.first_seen(),
                        observations=ledger.latest_feed_observations())
    # Repeat observations measure current growth. Preserve the first seen event for arrival age.
    already_seen = ledger.seen_post_ids()
    for p, sc, parts in ranked:
        # Passes a minute apart would write every post every minute; growth needs a snapshot every few minutes.
        if p.post.post_id in already_seen and time.monotonic() - _OBSERVED.get(p.post.post_id, -1e9) < OBSERVE_EVERY_S:
            continue
        _OBSERVED[p.post.post_id] = time.monotonic()
        author = p.post.author
        ledger.record(
            p.post.post_id, "feed_observed" if p.post.post_id in already_seen else "seen", score=round(sc, 3),
            author_id=p.post.author_id,
            author_username=author.username if author else None,
            author_public_metrics=author.public_metrics if author else None,
            author_observed_at=author.observed_at.isoformat() if author else None,
            post_created_at=p.post.created_at.isoformat(),
            post_public_metrics=p.post.public_metrics,
            topics=p.post.topics, urls=p.post.urls, media_note=p.post.media_note, lang=p.post.lang,
            suggested_urls=[link.get("url") for link in p.suggested_source_links_with_counts[:5]],
            **{k: round(v, 3) for k, v in parts.items()},
        )
    for p, sc, parts in ranked[: num_posts + 5]:
        print(f"  {p.post.post_id} score={sc:.2f} {parts}")
    # Live notes go only to posts young enough to still be read: of our first 28 live notes, 4 of one day's 10
    # went to posts 19 to 23 hours old. Dry runs keep older posts, for measurement.
    max_age = float(os.getenv("MAX_POST_AGE_H") or 8)
    if not dry_run and not test_mode:
        ranked = [t for t in ranked if t[2]["age_h"] < max_age]
        # Research only posts that raters are likely to be looking at: somebody has asked for a note, and either the
        # requests are growing while the post is in our feed, there are REQUESTS_ALONE or more, or X's projection
        # puts the post at VIEWS_24H_MIN or more views at 24 hours. Replayed over 1,305 feed posts of Dec 9-19, posts
        # picked this way got a Helpful note 25.4% of the time (232 picks, 21 a day; 22.0% in the later half),
        # against 19.9% (297; 16.1%) when other posts with a request filled the rest of the cap. A minimum of two
        # requests did not help (20.6%; 14.0%). fit_selection run 51126219899.
        views_min = float(os.getenv("VIEWS_24H_MIN") or 1_000_000)
        alone = float(os.getenv("REQUESTS_ALONE") or 4)
        seen_req, now = ledger.first_seen_requests(), datetime.now(timezone.utc)
        def reasons(t):
            """(requests growing or many, projected reach high); both False when the post is left alone."""
            req_now, first = 2 ** t[2]["demand"] - 1, seen_req.get(str(t[0].post.post_id))
            if req_now < 1 - 1e-6:
                return False, False
            grew = bool(first) and (now - first[0]).total_seconds() <= 7200 and req_now - first[1] >= 1 - 1e-6
            return grew or req_now >= alone - 1e-6, 10 ** t[2]["views_24h"] >= views_min
        # Speed: on 2,211 first-50 notes of writers under the same daily limit, 7% were rated Helpful when written within
        # an hour of the post entering the feed, 4% at two to four hours and 1% later (compare_writers run on data to
        # Dec 21). So a post is dropped PICK_MAX_MIN after we first saw it, and the newest pick goes first.
        # Free places: research often ends without a note, which left the cap unused. While more than FILL_KEEP places
        # are free, posts first seen under FILL_MAX_MIN ago with one request are researched too. Replayed on Dec 10-19:
        # 1.3 notes a day on Helpful-noted posts, weighted by speed, against 0.9 without (check_timing).
        # First minutes: views speeding up and replies coming in, measured from EARLY_FROM_MIN minutes after first sight
        # (selection.early_chance), tell more than requests do and come sooner. Replayed on Dec 9-18 with ten notes in any 24
        # hours: 2.2 notes a day on Helpful-noted posts at a median of 9 minutes after first sight with this signal first and
        # the rule above second, against 1.5 at 32 minutes with the rule alone, both weighted by speed (check_first_minutes).
        early_min, early_from, early_to = (float(os.getenv(k) or v) for k, v in (("EARLY_MIN", 0.14), ("EARLY_FROM_MIN", 4), ("EARLY_TO_MIN", 45)))
        first_rec = ledger.first_seen_records()
        chance = {}
        for t in ranked:
            pid = str(t[0].post.post_id)
            if pid in seen_req and pid in first_rec and early_from <= (now - seen_req[pid][0]).total_seconds() / 60 <= early_to:
                chance[pid] = early_chance(t[0].post.public_metrics or {}, 2 ** t[2]["demand"] - 1, first_rec[pid], now) or 0.0
        early = lambda t: chance.get(str(t[0].post.post_id), 0.0) >= early_min
        waited = lambda t: (now - seen_req[pid][0]).total_seconds() / 60 if (pid := str(t[0].post.post_id)) in seen_req else 0.0
        pick_max, fill_max = float(os.getenv("PICK_MAX_MIN") or 120), float(os.getenv("FILL_MAX_MIN") or 30)
        # With few places a day, a place goes only to a post that is speeding up strongly and has a request. Replayed on the
        # feed of Dec 9-23: 8.7 such posts a day before Dec 19 and 6.6 after, 43% and 42% of them with a Helpful note against
        # 11% and 9% of all posts, 1 of 120 with a Not Helpful one, 5-7 minutes after first sight (check_strict). Asking for a
        # request gained since first sight left 2.2 a day at 27 minutes, and research ends with a note on about one in four.
        strong_min = float(os.getenv("STRONG_MIN") or 0.3)
        def strong(t):
            pid = str(t[0].post.post_id)
            return chance.get(pid, 0.0) >= strong_min and 2 ** t[2]["demand"] - 1 >= 1 - 1e-6
        picks = sorted((t for t in ranked if (strong(t) if few_places else early(t)) or not few_places and (any(reasons(t)) and waited(t) <= pick_max)),
                       key=lambda t: (not (early(t) or reasons(t)[0]), waited(t)))
        keep = int(os.getenv("FILL_KEEP") or 3)
        free = daily_cap - ledger.submitted_last_24h(test_mode) if daily_cap else keep
        fills = sorted((t for t in ranked if not early(t) and not any(reasons(t)) and t[2]["demand"] >= 1 - 1e-6 and waited(t) <= fill_max), key=waited)
        fills = [] if few_places else fills[: min(2, max(0, free - keep))]  # two at a time, so that a pass stays short
        for t in picks + fills:
            pid = str(t[0].post.post_id)
            if pid in _RUNNING:
                continue  # keep the minute its research started
            _PICKED[pid] = {"pick": "strong" if few_places else "early" if early(t) else "requests" if reasons(t)[0] else "reach" if reasons(t)[1] else "fill",
                            "early_chance": round(chance[pid], 3) if pid in chance else None, "waited_min": round(waited(t), 1)}
        print(f"  {sum(map(early, picks))} posts speeding up in their first minutes (chance {early_min:g}+, best of {len(chance)}: {max(chance.values(), default=0):.2f})")
        print(f"  {len(picks)} picks (growing or {alone:g}+ requests, or a request and {views_min:,.0f}+ projected views; seen under {pick_max:g} min ago) "
              f"and {len(fills)} fresh posts with a request, of {len(ranked)} under {max_age:g}h")
        if few_places:
            print(f"  Few places a day: only posts at {strong_min:g}+ with a request, {len(picks)} now")
        ranked = picks + fills
    ranked = [t for t in ranked if str(t[0].post.post_id) not in _RUNNING]
    if background:
        num_posts = min(num_posts, max(0, concurrency - len(_RUNNING)))  # the rest is ranked again in the next pass
    eligible_posts = [p for p, _, _ in ranked[:num_posts]]
    if skipped:
        print(f"  Skipping {len(skipped)} posts already handled (see data/ledger.jsonl)")
    print(
        f"  Eligible Post IDs: {', '.join([str(post_with_context.post.post_id) for post_with_context in eligible_posts])}\n"
    )
    if not pause:
        seen_at = ledger.first_seen()
        start, why = dispatch.should_start([(sc, seen_at.get(str(p.post.post_id))) for p, sc, _ in ranked])
        print(f"Start the model: {'yes' if start else 'no'} ({why})")
        if not start:
            pause = "waiting for more or stronger posts: " + why
    if pause:
        print(f"Not researching this run: {pause}.")
        ledger.record("-", "run_summary", processed=0, reason=pause, test_mode=test_mode, **_spend_since_last_summary())
        return
    if len(eligible_posts) == 0:
        print("No posts to process.")
        ledger.record("-", "run_summary", processed=0, test_mode=test_mode, **_spend_since_last_summary())
        return

    submitted_before = ledger.submitted_last_24h(test_mode=test_mode)
    state = {"started": 0, "reserved": 0}
    lock = threading.Lock()

    def reserve_submission() -> bool:
        # Keep the target exact while researching multiple candidates for the last open slot.
        # A failed API call consumes this run's reservation. The next run refreshes X and retries.
        with lock:
            if state["reserved"] >= remaining_target:
                return False
            state["reserved"] += 1
            return True

    def room_left() -> bool:
        """Checked again just before a note is sent: notes researched side by side must not pass the cap together."""
        return not daily_cap or dry_run or ledger.submitted_last_24h(test_mode=test_mode) < daily_cap

    def run_one(post: PostWithContext) -> None:
        with lock:
            if remaining_target is not None and state["reserved"] >= remaining_target:
                return
            if max_usd and USAGE["usd"] - usd0 >= max_usd:
                return
            if state.get("search_down"):
                return
            if daily_cap and not dry_run and ledger.submitted_last_24h(test_mode=test_mode) >= daily_cap:
                return
            state["started"] += 1
        if _worker(
            post, dry_run, test_mode,
            submit_guard=reserve_submission if remaining_target is not None else room_left,
        ) == "search_down":
            state["search_down"] = True  # stop starting posts: without search they would all be refused

    if background:
        for post in eligible_posts:
            _RUNNING[str(post.post.post_id)] = background.submit(_guarded, run_one, post)
        ledger.record("-", "run_summary", processed=len(eligible_posts), dry_run=dry_run, test_mode=test_mode, **_spend_since_last_summary())
        print(f"Started research on {len(eligible_posts)} posts; {len(_RUNNING)} in progress.")
        return

    if concurrency > 1:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            for future in [executor.submit(run_one, post) for post in eligible_posts]:
                future.result()
    else:
        for post in eligible_posts:
            run_one(post)

    stopped = len(eligible_posts) - state["started"]
    submitted = ledger.submitted_last_24h(test_mode=test_mode) - submitted_before
    ledger.record(
        "-", "run_summary", processed=state["started"], not_started=stopped, submitted=submitted,
        **_spend_since_last_summary(), dry_run=dry_run, test_mode=test_mode,
    )
    print(
        f"Done. Researched {state['started']} posts, submitted {submitted} notes. "
        f"Model: {USAGE['calls'] - calls0} calls, ${USAGE['usd'] - usd0:.3f}."
        + (f" Stopped early (budget/cap), {stopped} posts left for the next run." if stopped else "")
    )


if __name__ == "__main__":
    dotenv.load_dotenv()
    parser = argparse.ArgumentParser(description="Run note-writing bot once.")
    parser.add_argument("--num-posts", type=int, default=10, help="Number of posts to process")
    parser.add_argument("--fetch", type=int, default=50, help="How many eligible posts to fetch and rank (max 100)")
    parser.add_argument("--dry-run", action="store_true", help="Do not submit notes to the API, just print them to the console")
    parser.add_argument("--concurrency", type=int, default=1, help="Number of concurrent tasks to run")
    parser.add_argument(
        "--max-usd", type=float, default=float(os.getenv("MAX_USD_PER_RUN") or 0),
        help="Stop starting new posts once this run's xAI spend reaches this (0 = no limit)",
    )
    parser.add_argument(
        "--daily-cap", type=int, default=int(os.getenv("DAILY_NOTE_CAP") or 0),
        help="Stop once this many notes were submitted in the last 24h (0 = no limit)",
    )
    parser.add_argument(
        "--hourly-usd", type=float, default=float(os.getenv("HOURLY_USD_CAP") or 0),
        help="Cap xAI spend over the last hour across runs (0 = no limit)",
    )
    parser.add_argument(
        "--daily-usd", type=float, default=float(os.getenv("DAILY_USD_CAP") or 0),
        help="Cap xAI spend over the last 24h across runs (0 = no limit)",
    )
    parser.add_argument("--observe", action="store_true", help="Read and log the feed only; no research, no notes")
    parser.add_argument("--loop-minutes", type=float, default=0, help="Keep passing over the feed for this long (0 = one pass)")
    parser.add_argument("--interval", type=float, default=60, help="Seconds between the starts of passes when looping")
    args = parser.parse_args()
    _check_setup()
    end = time.monotonic() + args.loop_minutes * 60
    first = True
    background = ThreadPoolExecutor(max_workers=max(1, args.concurrency)) if args.loop_minutes > 0 else None
    while True:
        started = time.monotonic()
        try:
            main(
                num_posts=args.num_posts,
                fetch=min(args.fetch, 100),
                dry_run=args.dry_run,
                concurrency=args.concurrency,
                test_mode=os.getenv("TEST_MODE", "true").strip().lower() != "false",
                max_usd=args.max_usd,
                daily_cap=args.daily_cap,
                daily_usd=args.daily_usd,
                hourly_usd=args.hourly_usd,
                observe=args.observe,
                background=background,
            )
        except SystemExit as e:  # a later pass that cannot read the feed waits for the next one
            if first or args.loop_minutes <= 0:
                raise
            print(f"pass failed: {e}")
        first = False
        # Posts are noted best within minutes of entering the feed, and the feed lists the newest first, so passes
        # after the first read one page.
        os.environ["FEED_PAGES"] = os.getenv("LOOP_FEED_PAGES") or "1"
        if time.monotonic() + args.interval > end:
            break
        time.sleep(max(0.0, args.interval - (time.monotonic() - started)))
    if background:
        background.shutdown(wait=True)  # let notes in progress finish, then write down what they cost
        ledger.record("-", "run_summary", processed=0, reason="end of the loop", test_mode=os.getenv("TEST_MODE", "true").strip().lower() != "false",
                      **_spend_since_last_summary())
