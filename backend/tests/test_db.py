"""Tests for the per-request Supabase client (P2 component 2).

Scope, stated as plainly as in test_auth.py: these tests observe what this
backend puts ON THE WIRE. A loopback stand-in records every request, so the
assertions are about the bytes that left the process -- the headers, the query
string, the method, the body -- not about what the code meant to send.

They prove NOTHING about row-level security. No policy is evaluated, because no
real Postgres is involved: the stand-in answers whatever the test tells it to.
What they do prove is the property RLS depends on to work at all -- that the
caller's own verified token, and no other, reaches the database on every
request. Isolation of rows is Postgres's job and is verified by the two-user
behavioural test recorded in SPEC.md section 2 plus the opt-in integration test
in component 5.

The rig (keys, token factory, the Supabase stand-in) lives in conftest.py.
"""

import socket
import threading
from collections import Counter
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.db import (
    CONNECT_TIMEOUT_SECONDS,
    POOL_TIMEOUT_SECONDS,
    READ_TIMEOUT_SECONDS,
    TRANSPORT_RETRIES,
    WRITE_TIMEOUT_SECONDS,
    SupabaseContext,
    SupabaseRestError,
    get_http_client,
    _postgrest_code,
    get_supabase,
    http_error_for,
)

PUBLISHABLE_KEY = "sb_publishable_fake_for_tests"

# A probe application, as in test_auth.py: wiring this dependency into the real
# app is component 3's job, and testing through a local route keeps this file
# honest about what it covers.
probe_app = FastAPI()


@probe_app.get("/probe")
def probe_read(ctx: SupabaseContext = Depends(get_supabase)) -> dict:
    """Stands in for a future read endpoint, without being one.

    The try/except is the pattern components 3 and 4 will use: the data layer
    raises a sanitised SupabaseRestError and the endpoint decides what the
    client is told.
    """
    try:
        rows = ctx.request(
            "GET",
            "/applications",
            params={"select": "*", "status": "eq.applied"},
        )
    except SupabaseRestError as err:
        raise http_error_for(err) from None
    return {"user_id": str(ctx.user_id), "rows": rows}


@probe_app.post("/probe")
def probe_write(ctx: SupabaseContext = Depends(get_supabase)) -> dict:
    try:
        created = ctx.request(
            "POST",
            "/applications",
            json={"company": "Fake Co", "role": "Fake Role"},
            prefer="return=representation",
        )
    except SupabaseRestError as err:
        raise http_error_for(err) from None
    return {"created": created}


client = TestClient(probe_app, raise_server_exceptions=False)


def _get(token: str):
    return client.get("/probe", headers={"Authorization": f"Bearer {token}"})


def _post(token: str):
    return client.post("/probe", headers={"Authorization": f"Bearer {token}"})


def _last(stub) -> dict:
    return stub.rest_requests[-1]


# --- 1. forwarding ----------------------------------------------------------


def test_caller_token_is_forwarded_verbatim(supabase_stub, make_token):
    """The exact token the caller presented reaches PostgREST.

    `Authorization` is what Supabase evaluates RLS against, so this assertion
    is the foundation the whole tenancy model rests on: if the forwarded token
    were ours rather than theirs, every policy would resolve the wrong user.
    """
    token = make_token()
    assert _get(token).status_code == 200

    assert supabase_stub.rest_request_count == 1
    assert _last(supabase_stub)["headers"]["Authorization"] == f"Bearer {token}"


def test_publishable_key_is_sent_as_apikey(supabase_stub, make_token):
    """The gateway reads `apikey`; RLS reads `Authorization`. Both are sent."""
    assert _get(make_token()).status_code == 200
    assert _last(supabase_stub)["headers"]["apikey"] == PUBLISHABLE_KEY


def test_request_shape_is_what_we_intended(supabase_stub, make_token):
    """Method, path and query string, as they actually left the process.

    Query parameters go through httpx rather than string interpolation, so they
    are URL-encoded. PostgREST reads filters out of the query string, which
    makes unencoded interpolation a way to inject filter syntax.
    """
    assert _get(make_token()).status_code == 200
    recorded = _last(supabase_stub)
    assert recorded["method"] == "GET"
    assert recorded["path"] == "/rest/v1/applications"
    assert "select=%2A" in recorded["query"] or "select=*" in recorded["query"]
    assert "status=eq.applied" in recorded["query"]


def test_prefer_header_is_forwarded_on_writes(supabase_stub, make_token):
    supabase_stub.rest_body = [{"id": str(uuid4())}]
    assert _post(make_token()).status_code == 200
    assert _last(supabase_stub)["headers"]["Prefer"] == "return=representation"


def test_write_body_carries_no_user_id(supabase_stub, make_token):
    """`user_id` must be absent from the payload, not present-and-null.

    001_schema.sql declares `user_id uuid not null default auth.uid()`. Postgres
    applies a column default only when the column is OMITTED -- an explicit null
    is a value, so it would be assigned and then rejected by NOT NULL. Omitting
    the key is also what stops a client claiming another user's id.

    Asserted on the serialised body, because the distinction between "absent"
    and "null" disappears in most other places.
    """
    supabase_stub.rest_body = [{"id": str(uuid4())}]
    assert _post(make_token()).status_code == 200
    body = _last(supabase_stub)["body"]
    assert "user_id" not in body
    assert body == {"company": "Fake Co", "role": "Fake Role"}


# --- 2. isolation -----------------------------------------------------------


def test_shared_client_never_holds_an_authorization_header(supabase_stub, make_token):
    """The invariant the whole design rests on, checked at three moments.

    If the shared client ever acquired an Authorization header, one caller's
    token would become the default for every later request -- which is exactly
    the failure mode of the Supabase SDK's `auth(token)`, and the reason this
    module does not use it.
    """
    http_client = get_http_client()
    assert "authorization" not in http_client.headers  # before

    assert _get(make_token()).status_code == 200
    assert "authorization" not in http_client.headers  # after one request

    assert _get(make_token()).status_code == 200
    assert "authorization" not in http_client.headers  # after several

    # The apikey, which legitimately belongs to the client, is still there.
    assert http_client.headers["apikey"] == PUBLISHABLE_KEY


def test_sequential_callers_do_not_inherit_each_others_tokens(
    supabase_stub, make_token
):
    """Two users in a row, through the same pooled client."""
    token_a = make_token(sub=str(uuid4()))
    token_b = make_token(sub=str(uuid4()))
    assert token_a != token_b

    assert _get(token_a).status_code == 200
    assert _last(supabase_stub)["headers"]["Authorization"] == f"Bearer {token_a}"

    assert _get(token_b).status_code == 200
    assert _last(supabase_stub)["headers"]["Authorization"] == f"Bearer {token_b}"

    forwarded = [r["headers"]["Authorization"] for r in supabase_stub.rest_requests]
    assert forwarded == [f"Bearer {token_a}", f"Bearer {token_b}"]


def test_four_concurrent_callers_are_isolated(supabase_stub, make_token):
    """The real test of the design: interleaved traffic through one client.

    Four users, 25 requests each, on separate threads against one shared
    connection pool. If the token were stored on the client -- the SDK's
    pattern -- this is where tokens would cross and a user would read another
    user's rows. Every request must carry its own.
    """
    tokens = {f"user{i}": make_token(sub=str(uuid4())) for i in range(4)}
    assert len(set(tokens.values())) == 4

    errors: list[BaseException] = []

    def worker(token: str) -> None:
        try:
            for _ in range(25):
                response = _get(token)
                assert response.status_code == 200
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(t,)) for t in tokens.values()]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors, errors
    assert supabase_stub.rest_request_count == 100

    counts = Counter(r["headers"]["Authorization"] for r in supabase_stub.rest_requests)
    assert len(counts) == 4, "a token crossed between callers"
    assert set(counts.values()) == {25}
    for token in tokens.values():
        assert counts[f"Bearer {token}"] == 25

    assert "authorization" not in get_http_client().headers


def test_context_is_frozen_and_hides_the_token_in_its_repr(supabase_stub):
    """Two small guards on the context object.

    Frozen, so neither identity can be reassigned mid-request. And the token is
    excluded from __repr__, because a frozen dataclass would otherwise print it
    in full inside any log line, assertion failure or traceback frame
    containing the object.
    """
    ctx = SupabaseContext(user_id=uuid4(), token="super-secret-token")

    assert "super-secret-token" not in repr(ctx)
    assert str(ctx.user_id) in repr(ctx)

    with pytest.raises(Exception):
        ctx.token = "replaced"  # type: ignore[misc]


# --- 3. no privileged credentials ------------------------------------------


def test_only_the_publishable_key_is_ever_sent(supabase_stub, make_token):
    """No service-role key, no JWT secret, nothing privileged.

    There is nothing to leak -- Settings models no field for either, so no code
    path can read them -- but this pins the outbound side too.
    """
    assert _get(make_token()).status_code == 200
    headers = _last(supabase_stub)["headers"]

    assert headers["apikey"] == PUBLISHABLE_KEY
    joined = " ".join(f"{k}:{v}" for k, v in headers.items()).lower()
    for forbidden in ("service_role", "sb_secret", "jwt_secret", "secret_key"):
        assert forbidden not in joined


def test_settings_expose_no_privileged_credential(supabase_stub):
    from app.config import get_settings

    settings = get_settings()
    for attr in ("supabase_secret_key", "supabase_jwt_secret", "service_role_key"):
        assert not hasattr(settings, attr)


# --- 4. invalid authentication reaches no database -------------------------


@pytest.mark.parametrize(
    "bad",
    ["not-a-jwt", "aaa.bbb.ccc", ""],
)
def test_invalid_token_makes_zero_outbound_requests(supabase_stub, bad):
    """A rejected caller must not cost a database round trip.

    Component 1's dependency is a precondition of this one in the dependency
    graph, so a 401 happens while dependencies resolve and the handler never
    runs. Asserted by counting requests at the stand-in rather than by reading
    the code.
    """
    response = _get(bad)
    assert response.status_code == 401
    assert supabase_stub.rest_request_count == 0


def test_expired_token_makes_zero_outbound_requests(supabase_stub, make_token):
    import time

    response = _get(make_token(exp=int(time.time()) - 60))
    assert response.status_code == 401
    assert supabase_stub.rest_request_count == 0


def test_missing_header_makes_zero_outbound_requests(supabase_stub):
    response = client.get("/probe")
    assert response.status_code == 401
    assert supabase_stub.rest_request_count == 0


# --- 5. configuration ------------------------------------------------------


def test_client_is_configured_as_designed(supabase_stub):
    """All four timeout phases set explicitly, and retries off.

    httpx's single-number timeout would apply one value to four different
    questions. Separating them is the design; this asserts it rather than
    leaving it to a comment.
    """
    http_client = get_http_client()

    assert http_client.timeout.connect == CONNECT_TIMEOUT_SECONDS == 5.0
    assert http_client.timeout.read == READ_TIMEOUT_SECONDS == 10.0
    assert http_client.timeout.write == WRITE_TIMEOUT_SECONDS == 10.0
    assert http_client.timeout.pool == POOL_TIMEOUT_SECONDS == 5.0

    # httpx normalises base_url with a trailing slash, so rstrip it rather
    # than asserting the raw string we passed in.
    assert str(http_client.base_url).rstrip("/").endswith("/rest/v1")
    # Internal attribute, used knowingly: there is no public accessor for the
    # transport's retry count, and asserting 0 is worth more than leaving the
    # explicit `retries=TRANSPORT_RETRIES` unverified. The behavioural
    # no-retry test below does not depend on this.
    assert http_client._transport._pool._retries == TRANSPORT_RETRIES == 0


def test_http_client_is_cached_not_rebuilt(supabase_stub):
    """One client per process, so the pool is actually a pool."""
    assert get_http_client() is get_http_client()


# --- 6. error handling and sanitisation ------------------------------------


def test_connection_failure_returns_503(supabase_stub, make_token):
    """A database we cannot reach is 503, and distinctly not 401.

    The stand-in is stopped only AFTER a successful request, which matters: the
    JWKS key set is cached by then, so token verification still succeeds
    without a network call and the failure can only come from the data layer.
    The asserted detail confirms which layer answered.
    """
    token = make_token()
    assert _get(token).status_code == 200

    supabase_stub.stop()

    response = _get(token)
    assert response.status_code == 503
    assert response.json()["detail"] == "Database unavailable"


def test_upstream_server_error_returns_502(supabase_stub, make_token):
    supabase_stub.rest_status = 500
    supabase_stub.rest_body = {"message": "internal"}

    response = _get(make_token())
    assert response.status_code == 502
    assert response.json()["detail"] == "Database error"


def test_upstream_client_error_returns_502_not_a_client_4xx(supabase_stub, make_token):
    """An upstream 4xx is our integration fault, not the caller's.

    By this point the caller is authenticated -- component 1 verified them. A
    403 from PostgREST therefore means our gate and the database's disagree,
    which a caller cannot act on and should not be asked to.
    """
    supabase_stub.rest_status = 403
    supabase_stub.rest_body = {"code": "42501", "message": "permission denied"}

    response = _get(make_token())
    assert response.status_code == 502


def test_rest_error_carries_the_code_and_nothing_else(supabase_stub, make_token):
    """The exception keeps PostgREST's `code`, and drops the prose.

    `code` is a short machine-readable token, useful for deciding what to do.
    `message`, `hint` and `details` are not kept anywhere -- see the next test
    for why.
    """
    ctx = SupabaseContext(user_id=uuid4(), token=make_token())
    supabase_stub.rest_status = 403
    supabase_stub.rest_body = {
        "code": "42501",
        "message": "new row violates row-level security policy",
        "hint": "Grant the required privileges with: GRANT SELECT ON public.applications TO anon;",
        "details": "Failing row contains (secret-company, secret-role)",
    }

    with pytest.raises(SupabaseRestError) as excinfo:
        ctx.request("GET", "/applications")

    error = excinfo.value
    assert error.upstream_status == 403
    assert error.code == "42501"
    assert not hasattr(error, "message")
    assert not hasattr(error, "hint")
    assert not hasattr(error, "details")
    # Even str() of the exception is built from the two sanitised fields only.
    rendered = str(error)
    assert "GRANT" not in rendered
    assert "secret-company" not in rendered
    assert "violates row-level security" not in rendered


# --- 6a. the `code` field is untrusted input -------------------------------
# `code` is the one field that survives sanitisation, so it is the one field
# that could carry hostile text into a log line, an exception message, or a
# future endpoint that branches on it. These drive _postgrest_code directly
# with a constructed response -- no server needed, and the boundary is the unit
# under test.


@pytest.mark.parametrize(
    "code",
    [
        "42501",      # Postgres SQLSTATE: insufficient privilege
        "22P02",      # SQLSTATE with an uppercase letter mid-string
        "23505",      # unique violation
        "PGRST116",   # PostgREST's own code family
        "P",          # lower bound: one character
        "ABCDEFGHIJKLMNOP",  # upper bound: exactly 16
    ],
)
def test_wellformed_codes_are_kept(code):
    """The formats this API genuinely produces must still come through.

    Includes both bounds, so a regex that silently excluded one-character or
    exactly-16-character codes would fail here rather than in production.
    """
    response = httpx.Response(403, json={"code": code, "message": "denied"})
    assert _postgrest_code(response) == code


def test_oversized_code_is_discarded():
    """17 characters, one past the bound.

    An unbounded string here is a log-injection and log-volume problem: this
    value can reach a log line, and nothing upstream limits its length.
    """
    response = httpx.Response(403, json={"code": "A" * 17})
    assert _postgrest_code(response) is None


def test_hugely_oversized_code_is_discarded():
    """The realistic abuse case, not just the off-by-one."""
    response = httpx.Response(403, json={"code": "X" * 100_000})
    assert _postgrest_code(response) is None


@pytest.mark.parametrize(
    "code",
    [
        "permission denied for table applications",  # prose
        "42501; DROP TABLE applications",            # punctuation and a payload
        "42501 GRANT SELECT ON public.applications", # a leaked hint, shaped as a code
        "<script>alert(1)</script>",                 # markup
        "42501\n2026-12-10 FAKE LOG LINE",           # newline: log injection
        "42501\r\nSet-Cookie: x=y",                  # CRLF: header injection shape
        "42501\n",                                   # trailing newline alone
        "42501 ",                                    # trailing space
        " 42501",                                    # leading space
        "42501-",                                    # trailing punctuation
        "pgrst116",                                  # lowercase
        "42_501",                                    # underscore
        "4250\u0131",                                # a non-ASCII lookalike character
        "",                                          # empty string
    ],
)
def test_arbitrary_text_codes_are_discarded(code):
    """Anything that is not strictly 1-16 uppercase alphanumerics is dropped.

    The two newline cases are why the implementation uses re.fullmatch rather
    than a pattern anchored with `$`: `$` also matches immediately before a
    trailing newline, so "42501\n" would pass an anchored check and carry a
    forged log line through.
    """
    response = httpx.Response(403, json={"code": code})
    assert _postgrest_code(response) is None


@pytest.mark.parametrize(
    "body",
    [
        {"code": 42501},            # a number, not a string
        {"code": None},             # explicit null
        {"code": ["42501"]},        # a list
        {"code": {"v": "42501"}},   # an object
        {"message": "no code key"}, # absent
        ["not", "an", "object"],    # a JSON array body
        "a bare string body",       # a JSON string body
    ],
)
def test_non_string_or_absent_codes_are_discarded(body):
    response = httpx.Response(403, json=body)
    assert _postgrest_code(response) is None


def test_non_json_error_body_yields_no_code():
    """A gateway error page is not PostgREST speaking."""
    response = httpx.Response(502, text="<html>Bad Gateway</html>")
    assert _postgrest_code(response) is None


def test_hostile_code_does_not_reach_the_exception_or_the_client(
    supabase_stub, make_token
):
    """End to end: a rejected code leaves the error with code None.

    Proves the discard actually propagates -- the exception carries no code,
    the response still says only "Database error", and none of the injected
    text appears anywhere in it.
    """
    hostile = "42501 GRANT ALL ON public.applications TO anon; -- leaked"
    token = make_token()
    supabase_stub.rest_status = 403
    supabase_stub.rest_body = {"code": hostile, "message": "denied"}

    ctx = SupabaseContext(user_id=uuid4(), token=token)
    with pytest.raises(SupabaseRestError) as excinfo:
        ctx.request("GET", "/applications")
    assert excinfo.value.upstream_status == 403
    assert excinfo.value.code is None
    assert "GRANT" not in str(excinfo.value)

    response = _get(token)
    assert response.status_code == 502
    assert response.json()["detail"] == "Database error"
    for leak in ("GRANT", "leaked", "anon", "DROP"):
        assert leak not in response.text


def test_error_response_leaks_neither_token_nor_postgrest_prose(
    supabase_stub, make_token
):
    """The leak test that matters most.

    A PostgREST error body can name the exact GRANT statement required, which
    is schema intelligence, and can echo the submitted row values, which is
    user data. Neither may reach a client. Nor may the bearer token.
    """
    token = make_token()
    supabase_stub.rest_status = 400
    supabase_stub.rest_body = {
        "code": "22P02",
        "message": "invalid input syntax for type uuid",
        "hint": "GRANT SELECT ON public.applications TO authenticated;",
        "details": "Failing row contains (Fake Co, Fake Role, leaked-value)",
    }

    response = _get(token)
    assert response.status_code == 502

    text = response.text
    assert token not in text
    assert token.rsplit(".", 1)[-1] not in text
    for leak in (
        "GRANT",
        "invalid input syntax",
        "Failing row contains",
        "leaked-value",
        "22P02",
    ):
        assert leak not in text


def test_failed_write_is_attempted_exactly_once(supabase_stub, make_token):
    """No retry on a write, measured.

    PostgREST writes are not idempotent, so a retried POST risks a duplicate
    row. Counted at the stand-in, which is independent of how httpx is
    configured.
    """
    supabase_stub.rest_status = 500
    supabase_stub.rest_body = {"message": "boom"}

    assert _post(make_token()).status_code == 502
    assert supabase_stub.rest_request_count == 1


def test_no_content_response_is_returned_as_none(supabase_stub, make_token):
    """A 204, or an empty 200 from a write without `Prefer`, is not JSON.

    Parsing it would raise; returning None lets a handler distinguish "no body"
    from "empty list".
    """
    ctx = SupabaseContext(user_id=uuid4(), token=make_token())
    supabase_stub.rest_status = 204
    supabase_stub.rest_body = None

    assert ctx.request("DELETE", "/applications", params={"id": "eq.x"}) is None


def test_successful_body_is_parsed(supabase_stub, make_token):
    rows = [{"id": str(uuid4()), "company": "Fake Co"}]
    supabase_stub.rest_body = rows

    response = _get(make_token())
    assert response.status_code == 200
    assert response.json()["rows"] == rows


def test_non_json_success_is_treated_as_an_upstream_failure(supabase_stub, make_token):
    """A 2xx that is not JSON means we are not talking to PostgREST.

    Driven through httpx directly rather than the stand-in, which always
    answers JSON: a gateway returning an HTML success page is the realistic
    case, and guessing at it would be worse than failing.
    """
    ctx = SupabaseContext(user_id=uuid4(), token=make_token())

    def html_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    get_http_client.cache_clear()
    try:
        patched = httpx.Client(
            base_url="http://stand-in.invalid/rest/v1",
            transport=httpx.MockTransport(html_handler),
        )
        get_http_client.cache_clear()
        import app.db

        original = app.db.get_http_client
        app.db.get_http_client = lambda: patched  # type: ignore[assignment]
        try:
            with pytest.raises(SupabaseRestError) as excinfo:
                ctx.request("GET", "/applications")
            assert excinfo.value.upstream_status == 200
        finally:
            app.db.get_http_client = original  # type: ignore[assignment]
            patched.close()
    finally:
        get_http_client.cache_clear()


def test_http_error_for_maps_both_outcomes():
    """The translation table, directly."""
    assert http_error_for(SupabaseRestError(None)).status_code == 503
    assert http_error_for(SupabaseRestError(500)).status_code == 502
    assert http_error_for(SupabaseRestError(403, "42501")).status_code == 502
    assert http_error_for(SupabaseRestError(None)).detail == "Database unavailable"
    assert http_error_for(SupabaseRestError(500)).detail == "Database error"


def test_unused_port_is_not_how_this_suite_detects_failure():
    """Guard on the connection-failure test above.

    That test stops the stand-in rather than pointing at a closed port, because
    SUPABASE_URL drives the JWKS URL as well: moving it would break token
    verification and the test would pass on a 503 from the WRONG layer. This
    asserts the two details differ, so that confusion cannot go unnoticed.
    """
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    probe.close()

    assert (
        http_error_for(SupabaseRestError(None)).detail == "Database unavailable"
    ), "data-layer 503"
    from app.auth import _service_unavailable

    assert _service_unavailable().detail == "Authentication service unavailable"
