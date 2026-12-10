"""SupabaseContext.count and Content-Range parsing (P3 component 3).

Offline. Every request is served by httpx.MockTransport, so no socket opens and
no Supabase project is involved.

Why MockTransport here when tests/test_db.py uses the loopback SupabaseStub:
that stub sends a fixed set of response headers and has no way to vary
Content-Range, which is the whole subject of this file. Teaching it to would
mean editing a fixture every other component depends on. The transport is
swapped instead, which touches nothing shared -- and `count` and `_send` run
for real, so what is under test is still the code that will run in production.

The outbound-request assertions here are deliberately narrow (method, path,
query, Prefer). Token forwarding, apikey, client configuration and cross-caller
isolation are tests/test_db.py's subject and are not duplicated -- except for
one Authorization check, because `count` is a new caller of the forwarding path
and a regression there would be a cross-tenant leak.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable
from uuid import UUID, uuid4

import httpx
import pytest

from app.db import (
    COUNT_PREFER,
    SupabaseContext,
    SupabaseRestError,
    _content_range_total,
)

TABLE_PATH = "/ai_calls"
ASK_PARAMS = {"kind": "eq.ask", "created_at": "gte.2026-12-10T00:00:00Z"}
FAKE_TOKEN = "header.payload.signature-not-a-real-token"

# Planted in every fake error body. PostgREST's prose can name the exact GRANT
# a policy needs and can echo submitted values, so none of it may reach an
# exception or a log.
UPSTREAM_PROSE = "UPSTREAM_PROSE_MUST_NOT_LEAK_8e2d"

Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture
def ctx_and_requests(monkeypatch):
    """A real SupabaseContext whose shared client is backed by MockTransport.

    `_send` looks `get_http_client` up on the module at call time, so replacing
    it there is enough; the lru_cached real client is never built and no
    settings are read.
    """

    def build(handler: Handler) -> tuple[SupabaseContext, list[httpx.Request]]:
        seen: list[httpx.Request] = []

        def recording(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return handler(request)

        client = httpx.Client(
            transport=httpx.MockTransport(recording),
            base_url="https://project.example.invalid/rest/v1",
            headers={"apikey": "fake-publishable-key"},
        )
        monkeypatch.setattr("app.db.get_http_client", lambda: client)
        return SupabaseContext(user_id=uuid4(), token=FAKE_TOKEN), seen

    return build


def counted(total: str) -> Handler:
    """A PostgREST-style counted response carrying `total` in Content-Range."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(206, json=[], headers={"Content-Range": total})

    return handler


def failing(status: int, code: str = "42501") -> Handler:
    """An error response whose body carries a code and prose we must not leak."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            json={
                "code": code,
                "message": UPSTREAM_PROSE,
                "hint": f"grant select on ai_calls -- {UPSTREAM_PROSE}",
                "details": UPSTREAM_PROSE,
            },
        )

    return handler


# ---------------------------------------------------------------------------
# Content-Range parsing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("0-0/7", 7),
        ("0-0/0", 0),
        ("*/0", 0),
        ("0-24/3573", 3573),
        ("  0-0/12  ", 12),
        ("0-0/" + "9" * 12, int("9" * 12)),
    ],
)
def test_wellformed_content_range_totals_are_read(header: str, expected: int):
    assert _content_range_total(header) == expected


@pytest.mark.parametrize(
    "header",
    [
        None,
        "",
        "   ",
        "0-0/*",            # count not computed: planned/estimated, or ignored
        "*/*",
        "0-0",              # no total at all
        "/7",
        "7",
        "0-0/-7",
        "0-0/7.5",
        "0-0/ 7",
        "items 0-0/7",      # a range unit prefix is not what PostgREST sends
        "0-0/7\n42",        # fullmatch, not an anchored pattern
        "0-0/7; count=9",
        "<script>0-0/7</script>",
    ],
)
def test_unusable_content_range_yields_none(header: str | None):
    assert _content_range_total(header) is None


# ---------------------------------------------------------------------------
# The outbound request
# ---------------------------------------------------------------------------
def test_count_returns_the_total_from_the_header(ctx_and_requests):
    ctx, _ = ctx_and_requests(counted("0-0/7"))

    assert ctx.count(TABLE_PATH, params=ASK_PARAMS) == 7


def test_count_sends_one_get_with_the_callers_filters(ctx_and_requests):
    ctx, seen = ctx_and_requests(counted("0-0/3"))

    ctx.count(TABLE_PATH, params=ASK_PARAMS)

    (request,) = seen
    assert request.method == "GET"
    assert request.url.path.endswith("/ai_calls")
    query = dict(request.url.params)
    assert query["kind"] == "eq.ask"
    assert query["created_at"] == "gte.2026-12-10T00:00:00Z"


def test_count_asks_for_an_exact_count_and_a_single_narrow_row(ctx_and_requests):
    ctx, seen = ctx_and_requests(counted("0-0/3"))

    ctx.count(TABLE_PATH, params=ASK_PARAMS)

    assert seen[0].headers["Prefer"] == COUNT_PREFER
    assert COUNT_PREFER == "count=exact"
    query = dict(seen[0].url.params)
    # limit=1 bounds the body, not the count; select=id keeps that row small.
    assert query["limit"] == "1"
    assert query["select"] == "id"


def test_count_forwards_the_callers_token(ctx_and_requests):
    """A new caller of the forwarding path: a regression is a cross-tenant leak."""
    ctx, seen = ctx_and_requests(counted("0-0/1"))

    ctx.count(TABLE_PATH, params=ASK_PARAMS)

    assert seen[0].headers["Authorization"] == f"Bearer {FAKE_TOKEN}"


def test_count_sends_no_tenancy_filter(ctx_and_requests):
    """RLS is the single boundary; a user_id filter would be a second one."""
    ctx, seen = ctx_and_requests(counted("0-0/1"))

    ctx.count(TABLE_PATH, params=ASK_PARAMS)

    assert "user_id" not in dict(seen[0].url.params)
    assert "user_id" not in str(seen[0].url)


def test_count_does_not_mutate_the_callers_params(ctx_and_requests):
    """select and limit are added to a copy, not to the dict passed in."""
    ctx, _ = ctx_and_requests(counted("0-0/1"))
    params = dict(ASK_PARAMS)

    ctx.count(TABLE_PATH, params=params)

    assert params == ASK_PARAMS


def test_count_works_with_no_params_at_all(ctx_and_requests):
    ctx, seen = ctx_and_requests(counted("*/0"))

    assert ctx.count(TABLE_PATH) == 0
    assert dict(seen[0].url.params) == {"select": "id", "limit": "1"}


# ---------------------------------------------------------------------------
# Failure paths: every one of them fails closed
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("status", [400, 401, 403, 404, 409, 500, 503])
def test_upstream_error_statuses_raise(ctx_and_requests, status: int):
    ctx, _ = ctx_and_requests(failing(status))

    with pytest.raises(SupabaseRestError) as exc_info:
        ctx.count(TABLE_PATH, params=ASK_PARAMS)

    assert exc_info.value.upstream_status == status
    assert exc_info.value.code == "42501"


def test_transport_failure_raises_with_no_status(ctx_and_requests):
    """`upstream_status is None` is what http_error_for turns into a 503."""

    def exploding(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(UPSTREAM_PROSE, request=request)

    ctx, _ = ctx_and_requests(exploding)

    with pytest.raises(SupabaseRestError) as exc_info:
        ctx.count(TABLE_PATH, params=ASK_PARAMS)

    assert exc_info.value.upstream_status is None


def test_timeout_raises_with_no_status(ctx_and_requests):
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(UPSTREAM_PROSE, request=request)

    ctx, _ = ctx_and_requests(slow)

    with pytest.raises(SupabaseRestError) as exc_info:
        ctx.count(TABLE_PATH, params=ASK_PARAMS)

    assert exc_info.value.upstream_status is None


@pytest.mark.parametrize("header", [None, "0-0/*", "garbage"])
def test_a_success_without_a_readable_count_raises_nocount(
    ctx_and_requests, header: str | None
):
    """Never a zero. A broken count read as "none used" is a free allowance."""

    def handler(request: httpx.Request) -> httpx.Response:
        headers = {} if header is None else {"Content-Range": header}
        return httpx.Response(200, json=[], headers=headers)

    ctx, _ = ctx_and_requests(handler)

    with pytest.raises(SupabaseRestError) as exc_info:
        ctx.count(TABLE_PATH, params=ASK_PARAMS)

    assert exc_info.value.code == "NOCOUNT"


def test_count_never_returns_a_non_integer(ctx_and_requests):
    ctx, _ = ctx_and_requests(counted("0-0/7"))

    total = ctx.count(TABLE_PATH, params=ASK_PARAMS)

    assert isinstance(total, int) and not isinstance(total, bool)


@pytest.mark.parametrize("kind", ["status", "nocount", "transport"])
def test_count_failures_leak_neither_token_nor_postgrest_prose(
    ctx_and_requests, kind: str
):
    def nocount(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[], headers={"Content-Range": "nope"})

    def transport(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(UPSTREAM_PROSE, request=request)

    handlers: dict[str, Handler] = {
        "status": failing(500),
        "nocount": nocount,
        "transport": transport,
    }
    ctx, _ = ctx_and_requests(handlers[kind])

    with pytest.raises(SupabaseRestError) as exc_info:
        ctx.count(TABLE_PATH, params=ASK_PARAMS)

    rendered = f"{exc_info.value!s} {exc_info.value!r} {exc_info.value.args!r}"
    assert UPSTREAM_PROSE not in rendered
    assert FAKE_TOKEN not in rendered
    assert "grant" not in rendered.lower()


def test_a_hostile_postgrest_code_is_discarded_by_count_too(ctx_and_requests):
    """count reuses _postgrest_code, so the bounded-format rule still applies."""
    ctx, _ = ctx_and_requests(failing(500, code="'; drop table ai_calls; --"))

    with pytest.raises(SupabaseRestError) as exc_info:
        ctx.count(TABLE_PATH, params=ASK_PARAMS)

    assert exc_info.value.code is None


# ---------------------------------------------------------------------------
# Regression: the _send extraction must leave request() untouched
# ---------------------------------------------------------------------------
def test_request_still_returns_parsed_json(ctx_and_requests):
    rows = [{"id": "11111111-1111-1111-1111-111111111111", "company": "Acme Corp"}]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=rows)

    ctx, _ = ctx_and_requests(handler)

    assert ctx.request("GET", "/applications") == rows


def test_request_still_returns_none_for_an_empty_body(ctx_and_requests):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(204)

    ctx, _ = ctx_and_requests(handler)

    assert ctx.request("DELETE", "/applications") is None


def test_request_still_raises_on_an_error_status(ctx_and_requests):
    ctx, _ = ctx_and_requests(failing(403, code="42501"))

    with pytest.raises(SupabaseRestError) as exc_info:
        ctx.request("GET", "/applications")

    assert exc_info.value.upstream_status == 403
    assert exc_info.value.code == "42501"


def test_request_still_forwards_prefer_and_a_json_body(ctx_and_requests):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(201, json=[{"id": "x"}])

    ctx, seen = ctx_and_requests(handler)

    ctx.request(
        "POST", "/applications", json={"company": "Acme"}, prefer="return=representation"
    )

    assert seen[0].headers["Prefer"] == "return=representation"
    assert seen[0].read() == b'{"company":"Acme"}'


def test_request_keeps_its_public_signature():
    """Existing callers depend on this exactly; the extraction must not alter it."""
    parameters = inspect.signature(SupabaseContext.request).parameters

    assert list(parameters) == ["self", "method", "path", "params", "json", "prefer"]
    for name in ("params", "json", "prefer"):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters[name].default is None


def test_context_is_still_frozen_and_still_hides_its_token():
    ctx = SupabaseContext(user_id=UUID(int=1), token=FAKE_TOKEN)

    assert FAKE_TOKEN not in repr(ctx)
    with pytest.raises(Exception):
        ctx.token = "replaced"  # type: ignore[misc]
