"""The daily copilot allowance, and the ai_calls audit row.

Twenty ``ask`` calls per user per UTC day. Counting today's ``ai_calls`` rows
*is* the limiter: no separate counter column, so no upsert race to get wrong,
and the same rows are the debugging surface when someone reports the AI did not
work.

Synchronous throughout, because the database layer and the P2 routes are
synchronous. Wrapping a blocking HTTP call in ``async def`` would advertise
concurrency this code does not have.

Four properties worth stating, because each is a deliberate choice:

* **Only ``kind='ask'`` consumes the allowance.** Extraction is recorded in the
  same table but filtered out of the count. Extraction still spends the shared
  provider quota, which is a known and accepted gap: a user pasting job
  descriptions in a loop can exhaust the project-wide budget with no
  application-level ceiling. The brakes are indirect -- the input length cap, and
  extraction being once per application in normal use.

* **No user id anywhere.** The count sends no ``user_id`` filter and the insert
  carries no ``user_id`` value. Row-level security scopes the count through the
  forwarded JWT, and the column default ``auth.uid()`` fills the insert. A client
  cannot forge either side, and our own code cannot read or write another user's
  rows by passing a wrong identifier, because there is no identifier to pass.

* **A failed count is never zero.** Any failure -- transport, HTTP status,
  missing or uncomputed ``Content-Range`` -- raises ``QuotaUnavailable``, which
  the route turns into 503. Treating a broken count as "nothing used yet" would
  turn a database blip into unlimited free calls.

* **The audit row is written after the provider call, not before.**
  ``ai_calls.ok`` is ``NOT NULL`` and the table grants no ``UPDATE``, so a row
  cannot be reserved up front and completed later. The consequence is documented
  rather than engineered around: concurrent requests can all pass the pre-check,
  so the cap is a courtesy limit against sequential use, not a security control.
  Closing it would need ``UPDATE``, which is withheld precisely because
  ``UPDATE`` would let a user corrupt the count.

Nothing here logs a prompt, an answer, a token, a key, or any upstream message.
Only a kind and an exception class name are ever logged.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from app.ai_schemas import UsageSummary
from app.db import SupabaseContext, SupabaseRestError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ASK_DAILY_LIMIT = 20

# Mirrors the CHECK constraint on ai_calls.kind, so a typo fails here with a
# clear message instead of as a Postgres constraint violation from inside the
# HTTP layer.
AI_CALL_KINDS: tuple[str, ...] = ("ask", "extract")

# ai_calls.error holds a short failure code, never a message or a body.
MAX_ERROR_CODE_CHARS = 64

# PostgREST path for the table, passed straight to SupabaseContext.
TABLE_PATH = "/ai_calls"

# `return=minimal`, which differs from the applications router's
# `return=representation` -- deliberately, and the difference is the point.
#
# That router needs the stored row: it has to answer with the server-assigned
# id, the defaulted status and the trigger's updated_at. Nothing here needs
# anything back. An ai_calls row is written and never read in the same request,
# so asking PostgREST to serialise and return it would ship a row across the
# Tokyo hop to be dropped on arrival.
#
# Safe because db.py's request() already handles a bodyless response: it
# returns None when there is no content, which is the behaviour
# tests/test_db.py::test_no_content_response_is_returned_as_none pins. A
# JSON-parsing client would choke on the empty 201 that `minimal` produces;
# this one does not.
#
# One constant, so switching to `return=representation` is a one-line change if
# a later component wants the row.
INSERT_PREFER = "return=minimal"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class QuotaError(Exception):
    """Base. Carries a short code, never user content or upstream detail."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class QuotaExhausted(QuotaError):
    """Today's allowance is spent.

    Carries the summary so the route can say how many were used and when they
    come back, rather than a bare refusal.
    """

    def __init__(self, summary: UsageSummary) -> None:
        self.summary = summary
        super().__init__("quota_exhausted")


class QuotaUnavailable(QuotaError):
    """The allowance could not be determined, or the audit row not written.

    Deliberately distinct from ``QuotaExhausted``: "you have had your twenty" and
    "we do not know" are different answers to the user and different statuses.
    """


# ---------------------------------------------------------------------------
# Pure: the UTC day window
# ---------------------------------------------------------------------------
def current_utc_time() -> datetime:
    """The single place this module reads the clock.

    Every other function takes ``now`` as an argument, which is what makes the
    day-boundary behaviour testable without freezing time.
    """
    return datetime.now(timezone.utc)


def utc_day_start(now: datetime) -> datetime:
    """Midnight UTC of the day containing ``now``.

    A naive datetime is rejected rather than assumed to be UTC. ``astimezone``
    on a naive value silently treats it as local time, which gives a laptop in
    one region and a server in another two different windows for one input.
    """
    if now.tzinfo is None or now.tzinfo.utcoffset(now) is None:
        raise ValueError("now must be timezone-aware")
    as_utc = now.astimezone(timezone.utc)
    return as_utc.replace(hour=0, minute=0, second=0, microsecond=0)


def next_utc_reset(now: datetime) -> datetime:
    """Midnight UTC that ends the day containing ``now``.

    Sent to the client so the UI can say when questions return. Independent of
    the provider's own daily reset, which runs on a different schedule; this cap
    is ours.
    """
    return utc_day_start(now) + timedelta(days=1)


def postgrest_timestamp(moment: datetime) -> str:
    """Format an instant for a PostgREST filter value.

    Emits a ``Z`` suffix rather than ``+00:00`` on purpose: a ``+`` in a query
    value must be percent-encoded or PostgREST reads it as a space. Relying on
    the HTTP client to encode it correctly is a latent bug; having no ``+`` to
    encode removes the question.
    """
    if moment.tzinfo is None or moment.tzinfo.utcoffset(moment) is None:
        raise ValueError("moment must be timezone-aware")
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ask_count_params(now: datetime) -> dict[str, str]:
    """The PostgREST filters that count today's ask calls.

    Pure, so the exact query is assertable with no HTTP involved.

    Only a lower time bound is applied. An upper bound would exclude a row whose
    timestamp sits slightly in the future through clock skew, which would
    *under*-count -- the wrong direction for a limiter.
    """
    return {
        "kind": "eq.ask",
        "created_at": f"gte.{postgrest_timestamp(utc_day_start(now))}",
    }


def build_usage_summary(
    used: int,
    now: datetime,
    *,
    limit: int = ASK_DAILY_LIMIT,
) -> UsageSummary:
    """Assemble the allowance as the client sees it.

    ``used`` is reported as counted even when it exceeds the limit: that happens
    under the concurrency race described above, and reporting 21 of 20 is more
    honest than quietly clamping. ``remaining`` floors at zero, because a
    negative remaining means nothing to a UI.
    """
    safe_limit = max(0, limit)
    safe_used = max(0, used)
    return UsageSummary(
        limit=safe_limit,
        used=safe_used,
        remaining=max(0, safe_limit - safe_used),
        resets_at=next_utc_reset(now),
    )


def build_ai_call_row(
    *,
    kind: str,
    prompt_chars: int,
    ok: bool,
    error: str | None = None,
) -> dict[str, Any]:
    """Build the ai_calls insert payload.

    Notably absent: ``user_id``, so the column default ``auth.uid()`` fills it
    from the verified JWT and no client-supplied identity can reach the table;
    and ``created_at``, so the row is stamped by the database rather than by
    whatever the application believes the time to be.

    ``prompt_chars`` is a length, not the prompt. The schema stores the count
    specifically so user text lives in one place only.
    """
    if kind not in AI_CALL_KINDS:
        raise ValueError(f"kind must be one of {AI_CALL_KINDS}")

    row: dict[str, Any] = {
        "kind": kind,
        "prompt_chars": max(0, int(prompt_chars)),
        "ok": bool(ok),
    }
    if error is not None:
        row["error"] = str(error)[:MAX_ERROR_CODE_CHARS]
    return row


# ---------------------------------------------------------------------------
# Data access, through the existing request-scoped context
# ---------------------------------------------------------------------------
def count_ask_calls_today(ctx: SupabaseContext, now: datetime) -> int:
    """How many ``ask`` calls the caller has made since midnight UTC.

    Scoped to the caller by row-level security, not by a filter we write.

    ``SupabaseRestError`` is caught specifically rather than broadly: db.py
    guarantees it is the only exception ``count`` raises, so a wider catch would
    swallow genuine programming errors here and report them as a database
    problem. Its two fields are already sanitised upstream -- an upstream status
    and a bounded machine code, never a message, hint or row value -- so they
    are the two things safe to log. ``from None`` keeps the chain, and the httpx
    request it would carry, out of any traceback.
    """
    try:
        used = ctx.count(TABLE_PATH, params=ask_count_params(now))
    except SupabaseRestError as err:
        logger.warning(
            "ai_calls count failed: upstream_status=%s code=%s",
            err.upstream_status,
            err.code,
        )
        raise QuotaUnavailable("count_failed") from None

    if not isinstance(used, int) or isinstance(used, bool) or used < 0:
        raise QuotaUnavailable("count_invalid")
    return used


def require_ask_allowance(
    ctx: SupabaseContext,
    now: datetime,
    *,
    limit: int = ASK_DAILY_LIMIT,
) -> UsageSummary:
    """Return the caller's allowance, or refuse before any provider call.

    Raises ``QuotaExhausted`` when nothing is left, ``QuotaUnavailable`` when the
    count could not be established. Neither path spends a Gemini call: the
    cheapest request is the one never made.
    """
    used = count_ask_calls_today(ctx, now)
    summary = build_usage_summary(used, now, limit=limit)
    if summary.remaining <= 0:
        raise QuotaExhausted(summary)
    return summary


def record_ai_call(
    ctx: SupabaseContext,
    *,
    kind: str,
    prompt_chars: int,
    ok: bool,
    error: str | None = None,
) -> None:
    """Append one ai_calls row. Call this after the provider call, always.

    Every attempt is recorded, successful or not: a failed call still consumed
    provider quota and still belongs in the audit trail.

    Raises ``QuotaUnavailable("insert_failed")`` rather than swallowing a failed
    insert, so the decision belongs to the route and is visible in the code. The
    recommendation for ``ask`` is to log it and still return the answer -- the
    provider call is already paid for, and withholding the answer punishes the
    user for our database problem. The cost is a bounded under-count.
    """
    row = build_ai_call_row(
        kind=kind, prompt_chars=prompt_chars, ok=ok, error=error
    )

    try:
        ctx.request("POST", TABLE_PATH, json=row, prefer=INSERT_PREFER)
    except SupabaseRestError as err:
        logger.warning(
            "ai_calls insert failed: kind=%s upstream_status=%s code=%s",
            kind,
            err.upstream_status,
            err.code,
        )
        raise QuotaUnavailable("insert_failed") from None
