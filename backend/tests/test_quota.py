"""Tests for the daily copilot allowance.

Offline and synchronous. SupabaseContext is replaced by a fake that records the
calls it receives, so these tests assert *which* request the quota layer asks
for -- path, PostgREST filters, Prefer header, insert payload -- as well as how
its result is interpreted. The HTTP layer itself is covered by test_db_count.py.

The most important test here is
``test_a_failing_count_raises_rather_than_reporting_zero_used``: a database blip
must never read as a fresh allowance.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from app.db import SupabaseRestError
from app.quota import (
    ASK_DAILY_LIMIT,
    INSERT_PREFER,
    MAX_ERROR_CODE_CHARS,
    TABLE_PATH,
    QuotaExhausted,
    QuotaUnavailable,
    ask_count_params,
    build_ai_call_row,
    build_usage_summary,
    count_ask_calls_today,
    current_utc_time,
    next_utc_reset,
    postgrest_timestamp,
    record_ai_call,
    require_ask_allowance,
    utc_day_start,
)

NOON_UTC = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
IST = timezone(timedelta(hours=5, minutes=30))


class FakeContext:
    """Records count() and request() calls; optionally raises like the real one.

    When `boom` is set it raises SupabaseRestError, which is the only exception
    db.py lets out of count() or request(). Raising anything else here would
    test a path the real context cannot produce.
    """

    def __init__(self, count_result: Any = 0, boom: bool = False) -> None:
        self.count_calls: list[tuple[str, dict[str, Any] | None]] = []
        self.requests: list[dict[str, Any]] = []
        self._count_result = count_result
        self._boom = boom

    def count(self, path: str, *, params: dict[str, Any] | None = None) -> Any:
        self.count_calls.append((path, params))
        if self._boom:
            raise SupabaseRestError(500, "42501")
        return self._count_result

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: Any | None = None,
        prefer: str | None = None,
    ) -> Any:
        self.requests.append(
            {
                "method": method,
                "path": path,
                "params": params,
                "json": json,
                "prefer": prefer,
            }
        )
        if self._boom:
            raise SupabaseRestError(500, "42501")
        return None


# ---------------------------------------------------------------------------
# UTC day window
# ---------------------------------------------------------------------------
def test_day_start_is_midnight_utc_of_the_same_day():
    assert utc_day_start(NOON_UTC) == datetime(2026, 12, 10, tzinfo=timezone.utc)


def test_day_start_of_exact_midnight_is_itself():
    midnight = datetime(2026, 12, 10, tzinfo=timezone.utc)

    assert utc_day_start(midnight) == midnight


def test_day_start_converts_other_offsets_to_utc_first():
    """01:00 IST on the 11th is 19:30 UTC on the 10th: the window is the 10th."""
    assert utc_day_start(datetime(2026, 12, 11, 1, 0, tzinfo=IST)) == datetime(
        2026, 12, 10, tzinfo=timezone.utc
    )


def test_day_start_rejects_a_naive_datetime():
    with pytest.raises(ValueError):
        utc_day_start(datetime(2026, 12, 10, 12, 0))


def test_next_reset_is_the_following_midnight_utc():
    assert next_utc_reset(NOON_UTC) == datetime(2026, 12, 11, tzinfo=timezone.utc)


def test_next_reset_from_a_moment_before_midnight_is_that_midnight():
    nearly = datetime(2026, 12, 10, 23, 59, 59, tzinfo=timezone.utc)

    assert next_utc_reset(nearly) == datetime(2026, 12, 11, tzinfo=timezone.utc)


def test_current_utc_time_is_timezone_aware():
    now = current_utc_time()

    assert now.tzinfo is not None
    assert now.utcoffset() == timedelta(0)


# ---------------------------------------------------------------------------
# PostgREST filters
# ---------------------------------------------------------------------------
def test_timestamp_uses_a_z_suffix_not_a_plus_offset():
    """A '+' in a query value must be percent-encoded; Z avoids the question."""
    formatted = postgrest_timestamp(NOON_UTC)

    assert formatted == "2026-12-10T12:00:00Z"
    assert "+" not in formatted


def test_timestamp_rejects_a_naive_datetime():
    with pytest.raises(ValueError):
        postgrest_timestamp(datetime(2026, 12, 10, 12, 0))


def test_count_params_filter_ask_rows_since_midnight_utc():
    params = ask_count_params(NOON_UTC)

    assert params == {
        "kind": "eq.ask",
        "created_at": "gte.2026-12-10T00:00:00Z",
    }


def test_count_params_carry_no_user_id():
    """Tenancy is row-level security's job, not a filter of ours."""
    assert "user_id" not in ask_count_params(NOON_UTC)


def test_count_params_have_no_upper_time_bound():
    """An upper bound would drop a clock-skewed row and under-count."""
    params = ask_count_params(NOON_UTC)

    assert not any(value.startswith("lt") for value in params.values())


# ---------------------------------------------------------------------------
# UsageSummary arithmetic
# ---------------------------------------------------------------------------
def test_summary_for_an_unused_day():
    summary = build_usage_summary(0, NOON_UTC)

    assert (summary.limit, summary.used, summary.remaining) == (
        ASK_DAILY_LIMIT,
        0,
        ASK_DAILY_LIMIT,
    )
    assert summary.resets_at == datetime(2026, 12, 11, tzinfo=timezone.utc)


def test_summary_at_exactly_the_limit_has_nothing_remaining():
    summary = build_usage_summary(ASK_DAILY_LIMIT, NOON_UTC)

    assert summary.used == ASK_DAILY_LIMIT
    assert summary.remaining == 0


def test_summary_reports_an_overshoot_honestly_but_floors_remaining():
    """The concurrency race can push used past the limit; do not hide it."""
    summary = build_usage_summary(ASK_DAILY_LIMIT + 5, NOON_UTC)

    assert summary.used == ASK_DAILY_LIMIT + 5
    assert summary.remaining == 0


def test_summary_never_reports_negative_usage():
    assert build_usage_summary(-3, NOON_UTC).used == 0


# ---------------------------------------------------------------------------
# ai_calls insert payload
# ---------------------------------------------------------------------------
def test_row_never_carries_a_user_id_or_timestamp():
    row = build_ai_call_row(kind="ask", prompt_chars=100, ok=True)

    assert "user_id" not in row
    assert "created_at" not in row
    assert row == {"kind": "ask", "prompt_chars": 100, "ok": True}


def test_row_records_a_failure_with_a_short_code():
    row = build_ai_call_row(kind="ask", prompt_chars=100, ok=False, error="http_503")

    assert row["ok"] is False
    assert row["error"] == "http_503"


def test_row_truncates_an_over_long_error_code():
    row = build_ai_call_row(kind="extract", prompt_chars=1, ok=False, error="x" * 500)

    assert len(row["error"]) == MAX_ERROR_CODE_CHARS


def test_row_rejects_a_kind_outside_the_check_constraint():
    with pytest.raises(ValueError):
        build_ai_call_row(kind="summarise", prompt_chars=1, ok=True)


def test_row_clamps_a_negative_prompt_length():
    assert build_ai_call_row(kind="ask", prompt_chars=-5, ok=True)["prompt_chars"] == 0


# ---------------------------------------------------------------------------
# The count call
# ---------------------------------------------------------------------------
def test_count_asks_the_context_for_ai_calls_with_the_ask_filters():
    ctx = FakeContext(count_result=7)

    used = count_ask_calls_today(ctx, NOON_UTC)

    assert used == 7
    assert ctx.count_calls == [(TABLE_PATH, ask_count_params(NOON_UTC))]


def test_counting_writes_nothing():
    """A usage read must not consume quota or touch the table."""
    ctx = FakeContext(count_result=3)

    count_ask_calls_today(ctx, NOON_UTC)

    assert ctx.requests == []


def test_a_failing_count_raises_rather_than_reporting_zero_used():
    """A database blip must not hand out a fresh allowance."""
    ctx = FakeContext(boom=True)

    with pytest.raises(QuotaUnavailable) as exc_info:
        count_ask_calls_today(ctx, NOON_UTC)

    assert exc_info.value.code == "count_failed"


def test_a_failing_count_does_not_leak_upstream_detail():
    """The quota error carries its own short code, not the upstream one."""
    ctx = FakeContext(boom=True)

    with pytest.raises(QuotaUnavailable) as exc_info:
        count_ask_calls_today(ctx, NOON_UTC)

    exc = exc_info.value
    rendered = f"{exc!s} {exc!r} {exc.args!r}"
    assert "42501" not in rendered
    assert "500" not in rendered
    assert exc.args == (exc.code,)


@pytest.mark.parametrize("bad", [None, -1, "5", 3.0, True, [], {}])
def test_a_nonsensical_count_is_treated_as_unavailable(bad: Any):
    ctx = FakeContext(count_result=bad)

    with pytest.raises(QuotaUnavailable):
        count_ask_calls_today(ctx, NOON_UTC)


# ---------------------------------------------------------------------------
# The allowance decision
# ---------------------------------------------------------------------------
def test_allowance_is_granted_below_the_limit():
    summary = require_ask_allowance(FakeContext(count_result=19), NOON_UTC)

    assert summary.used == 19
    assert summary.remaining == 1


def test_allowance_is_refused_at_the_limit_and_carries_the_summary():
    ctx = FakeContext(count_result=ASK_DAILY_LIMIT)

    with pytest.raises(QuotaExhausted) as exc_info:
        require_ask_allowance(ctx, NOON_UTC)

    exhausted = exc_info.value
    assert exhausted.code == "quota_exhausted"
    assert exhausted.summary.remaining == 0
    assert exhausted.summary.used == ASK_DAILY_LIMIT
    assert exhausted.summary.resets_at == datetime(2026, 12, 11, tzinfo=timezone.utc)


def test_a_refused_allowance_spends_no_provider_call():
    """Refusal happens before Gemini: the cheapest call is the one never made."""
    ctx = FakeContext(count_result=ASK_DAILY_LIMIT)

    with pytest.raises(QuotaExhausted):
        require_ask_allowance(ctx, NOON_UTC)

    assert ctx.requests == []


def test_allowance_refusal_is_distinguishable_from_unavailability():
    """429 and 503 are different answers; the types keep them apart."""
    assert not issubclass(QuotaExhausted, QuotaUnavailable)
    assert not issubclass(QuotaUnavailable, QuotaExhausted)


def test_an_unavailable_count_does_not_grant_an_allowance():
    with pytest.raises(QuotaUnavailable):
        require_ask_allowance(FakeContext(boom=True), NOON_UTC)


def test_a_custom_limit_is_honoured_without_changing_the_default():
    summary = require_ask_allowance(FakeContext(count_result=2), NOON_UTC, limit=3)

    assert summary.limit == 3
    assert summary.remaining == 1
    assert ASK_DAILY_LIMIT == 20


# ---------------------------------------------------------------------------
# Recording a call
# ---------------------------------------------------------------------------
def test_recording_posts_one_row_without_a_user_id():
    ctx = FakeContext()

    record_ai_call(ctx, kind="ask", prompt_chars=1234, ok=True)

    (sent,) = ctx.requests
    assert sent["method"] == "POST"
    assert sent["path"] == TABLE_PATH
    assert sent["json"] == {"kind": "ask", "prompt_chars": 1234, "ok": True}
    assert "user_id" not in sent["json"]


def test_recording_asks_for_no_representation_back():
    """Nothing here reads the row, so shipping it back would be waste.

    db.py's request() returns None for a bodyless response, which is what
    `return=minimal` produces -- so this is safe as well as leaner.
    """
    ctx = FakeContext()

    record_ai_call(ctx, kind="ask", prompt_chars=1, ok=True)

    assert ctx.requests[0]["prefer"] == INSERT_PREFER
    assert INSERT_PREFER == "return=minimal"


def test_an_empty_insert_response_is_not_a_failure():
    """`return=minimal` yields None from request(); that is success, not an error."""
    ctx = FakeContext()

    record_ai_call(ctx, kind="ask", prompt_chars=1, ok=True)

    assert ctx.requests[0]["json"]["kind"] == "ask"


def test_a_programming_error_is_not_disguised_as_a_database_problem():
    """Only SupabaseRestError becomes QuotaUnavailable; real bugs propagate."""

    class BrokenContext:
        def count(self, path, *, params=None):
            raise TypeError("a genuine bug, not an upstream failure")

    with pytest.raises(TypeError):
        count_ask_calls_today(BrokenContext(), NOON_UTC)


def test_recording_an_extract_call_uses_the_extract_kind():
    ctx = FakeContext()

    record_ai_call(
        ctx, kind="extract", prompt_chars=9000, ok=False, error="timeout"
    )

    row = ctx.requests[0]["json"]
    assert row["kind"] == "extract"
    assert row["ok"] is False
    assert row["error"] == "timeout"


def test_a_failed_insert_is_surfaced_not_swallowed():
    ctx = FakeContext(boom=True)

    with pytest.raises(QuotaUnavailable) as exc_info:
        record_ai_call(ctx, kind="ask", prompt_chars=1, ok=True)

    assert exc_info.value.code == "insert_failed"


def test_a_failed_insert_does_not_leak_upstream_detail():
    ctx = FakeContext(boom=True)

    with pytest.raises(QuotaUnavailable) as exc_info:
        record_ai_call(ctx, kind="ask", prompt_chars=1, ok=True)

    assert "42501" not in repr(exc_info.value.args)
