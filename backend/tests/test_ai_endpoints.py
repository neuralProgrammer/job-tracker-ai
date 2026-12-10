"""GET /api/ai/conversations and GET /api/ai/usage (P3 component 5).

Same discipline as test_applications.py: the loopback stand-in records what left
the process, so the assertions are about bytes on the wire and the status codes
a client sees.

These tests prove NOTHING about row ownership, and cannot: the stand-in answers
whatever a test tells it to, so "user B cannot read user A's history" is
Postgres's job and is covered by the two-user behavioural test in SPEC.md
section 2. What IS in scope is everything that has to be true for row-level
security to do that job -- no ownership filter is ever sent, no user_id is ever
requested or written, the caller's own verified token is forwarded on every
call, and no column outside ConversationOut is ever selected.

/usage is tested two ways, because its path has two halves. Authentication and
the "no outbound request without a token" rule go through the real stand-in.
The success and failure bodies go through a dependency override, because
SupabaseContext.count reads a Content-Range header and the stand-in cannot vary
one -- teaching it to would mean editing a fixture 400 other tests depend on.
The HTTP layer under count() has its own 51 tests in test_db_count.py.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.ai_schemas import ConversationOut
from app.auth import get_current_user_id
from app.db import SupabaseContext, SupabaseRestError, get_supabase
from app.main import app
from app.quota import ASK_DAILY_LIMIT
from app.routers.ai import (
    CONVERSATION_SELECT_COLUMNS,
    CONVERSATIONS_ORDER,
    DEFAULT_CONVERSATIONS_LIMIT,
    MAX_CONVERSATIONS_LIMIT,
)

CONVERSATIONS_PATH = "/api/ai/conversations"
USAGE_PATH = "/api/ai/usage"
REST_PATH = "/rest/v1/conversations"

client = TestClient(app, raise_server_exceptions=False)

UPSTREAM_PROSE = "UPSTREAM_PROSE_MUST_NOT_LEAK_3f7a"


def _conversation(**overrides) -> dict:
    row = {
        "id": str(uuid4()),
        "question": "How many applications are at interview stage?",
        "answer": "Two: Fake Co and Example Ltd.",
        "created_at": "2026-12-09T18:30:00+00:00",
    }
    row.update(overrides)
    return row


def _get(path: str, token: str | None = None, **params):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.get(path, headers=headers, params=params)


def _last(stub) -> dict:
    return stub.rest_requests[-1]


def _query(stub) -> dict[str, list[str]]:
    """The last outbound query string, decoded.

    httpx percent-encodes the commas in a select= list, so assertions compare
    decoded values rather than searching the raw string.
    """
    return parse_qs(_last(stub)["query"])


class FakeCountingContext(SupabaseContext):
    """A real context whose count() answers without any HTTP.

    Subclasses SupabaseContext rather than duck-typing it, so the route is
    exercised with the type it actually declares, and so a signature change to
    count() breaks this instead of silently passing.
    """

    def __init__(self, used: int | None = None, fail: bool = False) -> None:
        super().__init__(user_id=uuid4(), token="fake.jwt.token")
        object.__setattr__(self, "_used", used)
        object.__setattr__(self, "_fail", fail)
        object.__setattr__(self, "count_calls", [])

    def count(self, path, *, params=None) -> int:
        self.count_calls.append((path, params))
        if self._fail:
            raise SupabaseRestError(500, "42501")
        return self._used


@pytest.fixture
def counting_ctx():
    """Override get_supabase with a context whose count() is scripted."""
    created: list[FakeCountingContext] = []

    def install(used: int | None = None, fail: bool = False) -> FakeCountingContext:
        ctx = FakeCountingContext(used=used, fail=fail)
        created.append(ctx)
        # BOTH overrides are needed. get_supabase supplies the context, but the
        # router also declares get_current_user_id as a router-level dependency
        # -- belt-and-braces auth that runs regardless -- and it would reject
        # the placeholder token before the handler ran.
        app.dependency_overrides[get_supabase] = lambda: ctx
        app.dependency_overrides[get_current_user_id] = lambda: ctx.user_id
        return ctx

    try:
        yield install
    finally:
        app.dependency_overrides.pop(get_supabase, None)
        app.dependency_overrides.pop(get_current_user_id, None)


# ===========================================================================
# GET /api/ai/conversations
# ===========================================================================
def test_conversations_returns_the_callers_history(supabase_stub, make_token):
    rows = [_conversation(), _conversation()]
    supabase_stub.rest_status = 200
    supabase_stub.rest_body = rows

    response = _get(CONVERSATIONS_PATH, make_token())

    assert response.status_code == 200
    body = response.json()
    assert len(body) == 2
    assert body[0]["question"] == rows[0]["question"]
    assert body[0]["answer"] == rows[0]["answer"]


def test_conversations_response_shape_is_exactly_the_model(supabase_stub, make_token):
    supabase_stub.rest_status = 200
    supabase_stub.rest_body = [_conversation()]

    (item,) = _get(CONVERSATIONS_PATH, make_token()).json()

    assert set(item) == set(ConversationOut.model_fields)
    assert "user_id" not in item


def test_conversations_requests_newest_first(supabase_stub, make_token):
    supabase_stub.rest_status = 200
    supabase_stub.rest_body = []

    _get(CONVERSATIONS_PATH, make_token())

    assert _query(supabase_stub)["order"] == [CONVERSATIONS_ORDER]
    assert CONVERSATIONS_ORDER == "created_at.desc"


def test_conversations_selects_only_the_model_columns(supabase_stub, make_token):
    supabase_stub.rest_status = 200
    supabase_stub.rest_body = []

    _get(CONVERSATIONS_PATH, make_token())

    assert _query(supabase_stub)["select"] == [CONVERSATION_SELECT_COLUMNS]
    assert "user_id" not in CONVERSATION_SELECT_COLUMNS


def test_conversations_sends_no_ownership_filter(supabase_stub, make_token):
    """RLS is the single tenancy boundary; a filter here would be a second."""
    supabase_stub.rest_status = 200
    supabase_stub.rest_body = []

    _get(CONVERSATIONS_PATH, make_token())

    assert "user_id" not in _last(supabase_stub)["query"]
    assert not any("user_id" in key for key in _query(supabase_stub))


def test_conversations_forwards_the_callers_token(supabase_stub, make_token):
    token = make_token()
    supabase_stub.rest_status = 200
    supabase_stub.rest_body = []

    _get(CONVERSATIONS_PATH, token)

    assert _last(supabase_stub)["headers"]["Authorization"] == f"Bearer {token}"


def test_conversations_is_a_read_only_get(supabase_stub, make_token):
    """No quota consumed, nothing written: a reviewer can browse history free."""
    supabase_stub.rest_status = 200
    supabase_stub.rest_body = []

    _get(CONVERSATIONS_PATH, make_token())

    assert [r["method"] for r in supabase_stub.rest_requests] == ["GET"]
    assert all("ai_calls" not in r["path"] for r in supabase_stub.rest_requests)


def test_empty_history_is_an_empty_list_not_an_error(supabase_stub, make_token):
    supabase_stub.rest_status = 200
    supabase_stub.rest_body = []

    response = _get(CONVERSATIONS_PATH, make_token())

    assert response.status_code == 200
    assert response.json() == []


# --- the limit --------------------------------------------------------------
def test_the_default_limit_is_sent(supabase_stub, make_token):
    supabase_stub.rest_status = 200
    supabase_stub.rest_body = []

    _get(CONVERSATIONS_PATH, make_token())

    assert _query(supabase_stub)["limit"] == [str(DEFAULT_CONVERSATIONS_LIMIT)]


def test_an_explicit_limit_is_honoured(supabase_stub, make_token):
    supabase_stub.rest_status = 200
    supabase_stub.rest_body = []

    _get(CONVERSATIONS_PATH, make_token(), limit=5)

    assert _query(supabase_stub)["limit"] == ["5"]


@pytest.mark.parametrize("bad", [0, -1, MAX_CONVERSATIONS_LIMIT + 1, "many", 1.5])
def test_an_out_of_range_limit_is_422_with_no_outbound_request(
    supabase_stub, make_token, bad
):
    response = _get(CONVERSATIONS_PATH, make_token(), limit=bad)

    assert response.status_code == 422
    assert supabase_stub.rest_request_count == 0


def test_the_maximum_limit_is_accepted(supabase_stub, make_token):
    supabase_stub.rest_status = 200
    supabase_stub.rest_body = []

    response = _get(CONVERSATIONS_PATH, make_token(), limit=MAX_CONVERSATIONS_LIMIT)

    assert response.status_code == 200
    assert _query(supabase_stub)["limit"] == [str(MAX_CONVERSATIONS_LIMIT)]


# --- failures ---------------------------------------------------------------
def test_an_upstream_error_becomes_502(supabase_stub, make_token):
    supabase_stub.rest_status = 500
    supabase_stub.rest_body = {"code": "XX000", "message": UPSTREAM_PROSE}

    response = _get(CONVERSATIONS_PATH, make_token())

    assert response.status_code == 502
    assert UPSTREAM_PROSE not in response.text
    assert "XX000" not in response.text


def test_an_unreachable_database_becomes_503(supabase_stub, make_token):
    token = make_token()
    # One successful call first, so the JWKS key set is cached. Otherwise
    # stopping the server breaks token verification and the answer is 401 --
    # testing the wrong failure.
    supabase_stub.rest_status = 200
    supabase_stub.rest_body = []
    assert _get(CONVERSATIONS_PATH, token).status_code == 200

    supabase_stub.stop()

    response = _get(CONVERSATIONS_PATH, token)

    assert response.status_code == 503
    assert response.json()["detail"] == "Database unavailable"


@pytest.mark.parametrize("body", [{"question": "x"}, "a string", 42, None])
def test_a_non_list_upstream_body_becomes_502(supabase_stub, make_token, body):
    supabase_stub.rest_status = 200
    supabase_stub.rest_body = body

    response = _get(CONVERSATIONS_PATH, make_token())

    assert response.status_code == 502
    assert response.json()["detail"] == "Database error"


def test_a_malformed_row_becomes_502_without_quoting_it(supabase_stub, make_token):
    """The ValidationError detail would quote the user's own question text."""
    supabase_stub.rest_status = 200
    supabase_stub.rest_body = [{"id": "not-a-uuid", "question": UPSTREAM_PROSE}]

    response = _get(CONVERSATIONS_PATH, make_token())

    assert response.status_code == 502
    assert UPSTREAM_PROSE not in response.text


# ===========================================================================
# GET /api/ai/usage
# ===========================================================================
def test_usage_reports_the_ask_allowance(counting_ctx):
    counting_ctx(used=7)

    response = client.get(USAGE_PATH, headers={"Authorization": "Bearer x"})

    assert response.status_code == 200
    body = response.json()
    assert body["limit"] == ASK_DAILY_LIMIT
    assert body["used"] == 7
    assert body["remaining"] == ASK_DAILY_LIMIT - 7
    assert "resets_at" in body


def test_usage_response_shape_is_exactly_the_model(counting_ctx):
    counting_ctx(used=0)

    body = client.get(USAGE_PATH, headers={"Authorization": "Bearer x"}).json()

    assert set(body) == {"limit", "used", "remaining", "resets_at"}


def test_usage_counts_only_ask_rows(counting_ctx):
    """Extraction writes to ai_calls but must not consume the allowance."""
    ctx = counting_ctx(used=3)

    client.get(USAGE_PATH, headers={"Authorization": "Bearer x"})

    (path, params) = ctx.count_calls[-1]
    assert path == "/ai_calls"
    assert params["kind"] == "eq.ask"


def test_usage_sends_no_ownership_filter(counting_ctx):
    ctx = counting_ctx(used=1)

    client.get(USAGE_PATH, headers={"Authorization": "Bearer x"})

    (_, params) = ctx.count_calls[-1]
    assert "user_id" not in params


def test_usage_counts_from_midnight_utc(counting_ctx):
    ctx = counting_ctx(used=1)

    client.get(USAGE_PATH, headers={"Authorization": "Bearer x"})

    (_, params) = ctx.count_calls[-1]
    assert params["created_at"].startswith("gte.")
    stamp = params["created_at"].removeprefix("gte.")
    assert stamp.endswith("T00:00:00Z")


def test_usage_resets_at_the_next_utc_midnight(counting_ctx):
    counting_ctx(used=1)

    body = client.get(USAGE_PATH, headers={"Authorization": "Bearer x"}).json()

    resets_at = datetime.fromisoformat(body["resets_at"])
    now = datetime.now(timezone.utc)
    assert resets_at > now
    assert resets_at - now <= timedelta(days=1)
    assert (resets_at.hour, resets_at.minute, resets_at.second) == (0, 0, 0)


def test_a_spent_allowance_reports_zero_remaining(counting_ctx):
    counting_ctx(used=ASK_DAILY_LIMIT)

    body = client.get(USAGE_PATH, headers={"Authorization": "Bearer x"}).json()

    assert body["used"] == ASK_DAILY_LIMIT
    assert body["remaining"] == 0


def test_an_overshoot_reports_zero_remaining_not_a_negative(counting_ctx):
    counting_ctx(used=ASK_DAILY_LIMIT + 3)

    body = client.get(USAGE_PATH, headers={"Authorization": "Bearer x"}).json()

    assert body["used"] == ASK_DAILY_LIMIT + 3
    assert body["remaining"] == 0


def test_a_failed_count_is_503_never_a_full_allowance(counting_ctx):
    """The one failure mode that must never look like good news."""
    counting_ctx(fail=True)

    response = client.get(USAGE_PATH, headers={"Authorization": "Bearer x"})

    assert response.status_code == 503
    assert "remaining" not in response.text
    assert str(ASK_DAILY_LIMIT) not in response.text


def test_a_failed_count_leaks_no_database_detail(counting_ctx):
    counting_ctx(fail=True)

    response = client.get(USAGE_PATH, headers={"Authorization": "Bearer x"})

    assert "42501" not in response.text
    assert "postgrest" not in response.text.lower()
    assert "gemini" not in response.text.lower()


def test_an_unreadable_count_is_503(counting_ctx):
    """count() returning None would be a quota of unknown size: refuse it."""
    counting_ctx(used=None)

    response = client.get(USAGE_PATH, headers={"Authorization": "Bearer x"})

    assert response.status_code == 503


def test_usage_writes_nothing(counting_ctx):
    ctx = counting_ctx(used=4)

    client.get(USAGE_PATH, headers={"Authorization": "Bearer x"})

    assert len(ctx.count_calls) == 1


# ===========================================================================
# Both endpoints: authentication, and no Gemini
# ===========================================================================
@pytest.mark.parametrize("path", [CONVERSATIONS_PATH, USAGE_PATH])
def test_no_token_is_401_with_no_outbound_request(supabase_stub, path):
    response = client.get(path)

    assert response.status_code in (401, 403)
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize("path", [CONVERSATIONS_PATH, USAGE_PATH])
def test_a_garbage_token_is_401_with_no_outbound_request(supabase_stub, path):
    response = _get(path, "not.a.jwt")

    assert response.status_code == 401
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize("path", [CONVERSATIONS_PATH, USAGE_PATH])
def test_an_expired_token_is_401_with_no_outbound_request(
    supabase_stub, make_token, path
):
    import time

    response = _get(path, make_token(exp=int(time.time()) - 60))

    assert response.status_code == 401
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize("path", [CONVERSATIONS_PATH, USAGE_PATH])
def test_neither_endpoint_calls_gemini(monkeypatch, supabase_stub, make_token, path):
    """Both are free. A provider call here would spend quota on a page load."""
    import app.gemini

    def explode(*args, **kwargs):
        raise AssertionError(f"{path} called Gemini")

    monkeypatch.setattr(app.gemini, "generate_content", explode)
    monkeypatch.setattr(app.gemini, "create_client", explode)
    supabase_stub.rest_status = 200
    supabase_stub.rest_body = []

    _get(path, make_token())
    # No assertion needed: explode() would have failed the test.


def test_health_is_still_public_after_mounting_the_ai_router():
    """Authentication is on the router, never on the application."""
    assert client.get("/health").status_code == 200
