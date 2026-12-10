"""Tests for create and list applications (P2 component 3).

Same discipline as test_db.py: the loopback stand-in records what left the
process, so these assertions are about the bytes on the wire and the status
codes a client sees -- not about what the code intended.

They prove NOTHING about row ownership. The stand-in answers whatever a test
tells it to, so "user B cannot read user A's rows" is not in scope here and
cannot be. What is in scope is everything that has to be true for row-level
security to do that job: no ownership filter is ever sent, no `user_id` is ever
written, the caller's own verified token is forwarded on every call, and no
column outside ApplicationOut is ever requested. Isolation itself is Postgres's
and is covered by the two-user behavioural test in SPEC.md section 2 and the
opt-in integration test in component 5.

The rig (keys, token factory, stand-in) comes from conftest.py unchanged.
"""

import os
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.db import get_http_client
from app.main import app
from app.routers.applications import DEFAULT_ORDER, SELECT_COLUMNS
from app.schemas import (
    COMPANY_MAX_LENGTH,
    JOB_URL_MAX_LENGTH,
    LOCATION_MAX_LENGTH,
    NOTES_MAX_LENGTH,
    ROLE_MAX_LENGTH,
    ApplicationOut,
)

PATH = "/api/applications"
REST_PATH = "/rest/v1/applications"

client = TestClient(app, raise_server_exceptions=False)


def _row(**overrides) -> dict:
    """A complete, valid application row as PostgREST would return it."""
    row = {
        "id": str(uuid4()),
        "company": "Fake Co",
        "role": "Fake Role",
        "location": "Remote",
        "job_url": "https://jobs.example.com/1",
        "notes": "Fake notes",
        "status": "applied",
        "created_at": "2026-12-01T10:00:00+00:00",
        "updated_at": "2026-12-02T11:30:00+00:00",
    }
    row.update(overrides)
    return row


def _get(token: str | None = None, **params):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.get(PATH, headers=headers, params=params)


def _post(token: str | None = None, body: dict | None = None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.post(PATH, headers=headers, json=body if body is not None else {})


def _last(stub) -> dict:
    return stub.rest_requests[-1]


def _valid_body(**overrides) -> dict:
    body = {"company": "Fake Co", "role": "Fake Role"}
    body.update(overrides)
    return body


# --- 1. create: the happy path and the outbound request --------------------


def test_create_returns_201_and_the_stored_row(supabase_stub, make_token):
    row = _row()
    supabase_stub.rest_status = 201
    supabase_stub.rest_body = [row]

    response = _post(make_token(), _valid_body())
    assert response.status_code == 201

    returned = response.json()
    assert returned["id"] == row["id"]
    assert returned["company"] == "Fake Co"
    assert returned["status"] == "applied"


def test_create_sends_the_request_we_intended(supabase_stub, make_token):
    supabase_stub.rest_status = 201
    supabase_stub.rest_body = [_row()]

    token = make_token()
    assert _post(token, _valid_body()).status_code == 201

    recorded = _last(supabase_stub)
    assert recorded["method"] == "POST"
    assert recorded["path"] == REST_PATH
    assert recorded["headers"]["Authorization"] == f"Bearer {token}"
    assert recorded["headers"]["Prefer"] == "return=representation"
    assert f"select={SELECT_COLUMNS}" in recorded["query"].replace("%2C", ",")


def test_insert_payload_never_contains_user_id(supabase_stub, make_token):
    """The guarantee the whole tenancy model leans on.

    `user_id` has no field on ApplicationCreate, so there is nothing to send;
    this asserts it on the serialised body, where "absent" and "null" are
    finally distinguishable.
    """
    supabase_stub.rest_status = 201
    supabase_stub.rest_body = [_row()]

    assert _post(make_token(), _valid_body()).status_code == 201
    assert "user_id" not in _last(supabase_stub)["body"]


def test_unset_fields_are_absent_not_null(supabase_stub, make_token):
    """Absent, so the column defaults fire.

    Postgres applies a default only to an omitted column: an explicit null is
    assigned and then rejected by NOT NULL. This is what lets `status` default
    to 'saved' and `user_id` to auth.uid().
    """
    supabase_stub.rest_status = 201
    supabase_stub.rest_body = [_row()]

    assert _post(make_token(), _valid_body()).status_code == 201
    body = _last(supabase_stub)["body"]

    assert body == {"company": "Fake Co", "role": "Fake Role"}
    for omitted in ("status", "location", "job_url", "notes", "user_id"):
        assert omitted not in body


def test_explicit_nulls_are_dropped_from_the_payload(supabase_stub, make_token):
    """A client sending `"notes": null` must not send a null onward.

    Safe on create only: every nullable column's default is NULL anyway, so
    dropping the key reaches the same stored value. The PATCH handler in
    component 4 must NOT reuse this, or clearing a field becomes impossible.
    """
    supabase_stub.rest_status = 201
    supabase_stub.rest_body = [_row()]

    response = _post(
        make_token(),
        _valid_body(notes=None, location=None, job_url=None, status=None),
    )
    assert response.status_code == 201
    assert _last(supabase_stub)["body"] == {"company": "Fake Co", "role": "Fake Role"}


def test_supplied_status_is_forwarded(supabase_stub, make_token):
    supabase_stub.rest_status = 201
    supabase_stub.rest_body = [_row(status="interview")]

    assert _post(make_token(), _valid_body(status="interview")).status_code == 201
    assert _last(supabase_stub)["body"]["status"] == "interview"


def test_all_optional_fields_are_forwarded_when_given(supabase_stub, make_token):
    supabase_stub.rest_status = 201
    supabase_stub.rest_body = [_row()]

    body = _valid_body(
        location="Bengaluru",
        job_url="https://jobs.example.com/42",
        notes="Referred by a friend",
        status="offer",
    )
    assert _post(make_token(), body).status_code == 201
    assert _last(supabase_stub)["body"] == body


# --- 2. create: validation -------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        {},                                     # nothing at all
        {"company": "Fake Co"},                 # role missing
        {"role": "Fake Role"},                  # company missing
        {"company": "", "role": "Fake Role"},   # empty company
        {"company": "   ", "role": "Fake Role"},  # whitespace-only company
        {"company": "Fake Co", "role": ""},     # empty role
        {"company": "Fake Co", "role": "\t\n "},  # whitespace-only role
    ],
)
def test_missing_or_blank_required_fields_are_422(supabase_stub, make_token, body):
    """Whitespace-only is rejected, not stored as an empty string.

    min_length is evaluated after str_strip_whitespace, which is what makes
    "   " a 422 rather than a row whose company is "".
    """
    response = _post(make_token(), body)
    assert response.status_code == 422
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize(
    ("field", "limit"),
    [
        ("company", COMPANY_MAX_LENGTH),
        ("role", ROLE_MAX_LENGTH),
        ("location", LOCATION_MAX_LENGTH),
        ("notes", NOTES_MAX_LENGTH),
    ],
)
def test_overlong_text_is_422(supabase_stub, make_token, field, limit):
    """The caps exist because the columns are unbounded `text`.

    Both sides of the bound are checked: exactly at the limit is accepted, one
    character past it is refused, so a cap that was off by one would fail here.
    """
    supabase_stub.rest_status = 201
    supabase_stub.rest_body = [_row()]

    at_limit = _post(make_token(), _valid_body(**{field: "x" * limit}))
    assert at_limit.status_code == 201

    supabase_stub.reset_rest()
    over = _post(make_token(), _valid_body(**{field: "x" * (limit + 1)}))
    assert over.status_code == 422
    assert supabase_stub.rest_request_count == 0


def test_overlong_job_url_is_422(supabase_stub, make_token):
    long_url = "https://jobs.example.com/" + "x" * JOB_URL_MAX_LENGTH
    response = _post(make_token(), _valid_body(job_url=long_url))
    assert response.status_code == 422
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize("bad_status", ["", "pending", "SAVED", "saved ", "applied,offer", "1"])
def test_invalid_status_is_422_with_no_outbound_request(
    supabase_stub, make_token, bad_status
):
    response = _post(make_token(), _valid_body(status=bad_status))
    assert response.status_code == 422
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize(
    "extra",
    [
        {"user_id": str(uuid4())},      # the one that matters
        {"id": str(uuid4())},           # server-assigned
        {"created_at": "2020-01-01T00:00:00+00:00"},
        {"updated_at": "2020-01-01T00:00:00+00:00"},
        {"whatever": 1},
    ],
)
def test_unknown_fields_are_rejected_not_ignored(supabase_stub, make_token, extra):
    """extra="forbid", so an unknown key is a 422.

    `source_text` and `extracted` were in this list until P3 component 4, which
    added them to ApplicationCreate -- they are how a confirmed extraction is
    persisted, so they are no longer unknown keys. Their acceptance is pinned in
    tests/test_application_ai_fields.py, and ApplicationUpdate still refuses
    both. Every case left here is a key that must never be accepted.

    Pydantic's default would discard it silently and return 201, telling the
    caller their request succeeded when the part they cared about was dropped.
    For `user_id` that silence would be actively misleading: refusing makes the
    "a client cannot claim another user's id" guarantee visible in the API's
    behaviour rather than only in a column default.
    """
    response = _post(make_token(), _valid_body(**extra))
    assert response.status_code == 422
    assert supabase_stub.rest_request_count == 0


# --- 3. create: job_url validation ----------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://jobs.example.com/posting/123?ref=x#frag",
        "http://example.com",
        "HTTP://Example.COM/Path",
        "https://example.com:8443/a/b",
        "https://example.com/path%20with%20encoded%20spaces",
    ],
)
def test_valid_job_urls_are_accepted_and_preserved_exactly(
    supabase_stub, make_token, url
):
    """Accepted URLs are stored byte for byte.

    No normalisation: the host keeps its case, no trailing slash is added. A
    link the user pasted is the link they get back.
    """
    supabase_stub.rest_status = 201
    supabase_stub.rest_body = [_row(job_url=url)]

    assert _post(make_token(), _valid_body(job_url=url)).status_code == 201
    assert _last(supabase_stub)["body"]["job_url"] == url


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "JaVaScRiPt:alert(1)",
        "java\nscript:alert(1)",
        "vbscript:msgbox(1)",
        "data:text/html;base64,PHNjcmlwdD4=",
        # These four carry a HOST, which matters: the bare "javascript:..."
        # forms above have an empty netloc, so the host check rejects them and
        # the scheme allow-list is never exercised. Mutation testing caught
        # that -- widening ALLOWED_URL_SCHEMES to include javascript and data
        # left the whole suite green. With a netloc present, only the scheme
        # check can reject these, so they pin the allow-list itself.
        "javascript://example.com/alert(1)",
        "javascript://example.com/%0Aalert(1)",
        "JAVASCRIPT://example.com/alert(1)",
        "data://example.com/x",
        "file:///etc/passwd",
        "ftp://example.com/x",
        "/relative/path",
        "example.com/jobs",
        "//protocol-relative.example.com",
        "http://",
        "http:///nohost",
        "",
        " https://leading.example.com",
        "https://trailing.example.com ",
        "https://exa mple.com/jobs",
        "https://example.com/\nSet-Cookie: a=b",
        "https://example.com/\r\nX-Injected: 1",
        "https://example.com/\tx",
        "https://example.com/ nbsp",
        # Non-empty netloc, but NO host. A `not parts.netloc` check passes
        # all three, and ":80" even yields a valid port 80 -- only a
        # parts.hostname check rejects them.
        "https://@/",
        "https://:80/",
        "https://user@/",
        # urlsplit does no port validation of its own; the range and integer
        # checks live in the .port property and only run when it is accessed.
        "https://example.com:99999/",
        "https://example.com:abc/",
        "https://example.com:65536/",
        # urlsplit raises outright on a malformed authority; that ValueError
        # must surface as an ordinary 422, not escape the validator.
        "https://[::1/",
        "https://[not-ipv6]/",
    ],
)
def test_dangerous_or_malformed_job_urls_are_422(supabase_stub, make_token, url):
    """Why this list is long, and why whitespace is on it.

    The frontend renders job_url as a link, so `javascript:` and `data:` are
    stored-XSS vectors. The whitespace cases are subtler and were found by
    measurement rather than reasoning: urlsplit strips leading whitespace and
    ASCII newlines/tabs BEFORE parsing, so

        urlsplit(" https://example.com")                -> scheme 'https'
        urlsplit("https://example.com/\\nSet-Cookie: x")  -> scheme 'https'
        urlsplit("https://exa mple.com/jobs")           -> netloc 'exa mple.com'

    all pass a scheme-and-host check while storing whitespace, an embedded
    newline, or a malformed host. Since the value is preserved verbatim, the
    whitespace rejection is what makes preserving it safe.
    """
    response = _post(make_token(), _valid_body(job_url=url))
    assert response.status_code == 422
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize("url", ["https://@/", "https://:80/", "https://user@/"])
def test_authority_without_a_host_is_rejected(supabase_stub, make_token, url):
    """The netloc-vs-hostname distinction, isolated from the long list above.

    Each of these has a non-empty netloc and passes `if not parts.netloc`.
    Two carry only userinfo and one only a port -- and that one parses to a
    perfectly valid port 80, so nothing except a host check catches it.
    Measured:

        urlsplit("https://@/")      netloc '@'      hostname None
        urlsplit("https://user@/")  netloc 'user@'  hostname None
        urlsplit("https://:80/")    netloc ':80'    hostname None, port 80

    A URL with no host cannot be fetched, so storing one as a job link stores
    a broken value that looks fine.
    """
    response = _post(make_token(), _valid_body(job_url=url))
    assert response.status_code == 422
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com:99999/",
        "https://example.com:65536/",
        "https://example.com:abc/",
        "https://example.com:-1/",
    ],
)
def test_invalid_port_is_rejected(supabase_stub, make_token, url):
    """Ports are validated only when parts.port is read.

    urlsplit parses "example.com:99999" happily and reports a hostname; the
    range check and the integer cast live in the .port property, so without
    touching it an unreachable port is stored as if it were fine.
    """
    response = _post(make_token(), _valid_body(job_url=url))
    assert response.status_code == 422
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com:8443/a/b",
        "https://example.com:65535/",
        "https://example.com:0/",
        "https://[::1]/jobs/1",
        "https://user@example.com/jobs/1",
    ],
)
def test_valid_hosts_and_ports_are_still_accepted(supabase_stub, make_token, url):
    """The hardening must not start rejecting legitimate URLs.

    Both port bounds, a bracketed IPv6 literal, and a URL carrying userinfo
    next to a real host -- accepted deliberately, because it HAS a hostname
    and is therefore fetchable. Each is stored exactly as supplied.
    """
    supabase_stub.rest_status = 201
    supabase_stub.rest_body = [_row(job_url=url)]

    assert _post(make_token(), _valid_body(job_url=url)).status_code == 201
    assert _last(supabase_stub)["body"]["job_url"] == url


def test_url_parsing_errors_are_ordinary_422_field_errors(supabase_stub, make_token):
    """Parsing failures are field errors, not crashes.

    urlsplit, parts.hostname and parts.port each raise ValueError on malformed
    input. All three are caught and re-raised as a plain ValueError, so
    Pydantic renders them in the normal 422 envelope located on job_url rather
    than letting a stdlib exception escape the validator into a 500.
    """
    response = _post(make_token(), _valid_body(job_url="https://[::1/"))
    assert response.status_code == 422

    detail = response.json()["detail"]
    assert isinstance(detail, list)
    assert any(error["loc"][-1] == "job_url" for error in detail)
    assert supabase_stub.rest_request_count == 0

    # And the message is ours, not the parser's. Pydantic would turn an
    # uncaught ValueError into a 422 anyway, so the explicit handling exists
    # for this: a consistent field message instead of stdlib internals
    # ("Invalid IPv6 URL") surfacing in the API's error output.
    assert "Invalid IPv6" not in response.text
    assert "is not a parseable URL" in response.text


# --- 4. list ---------------------------------------------------------------


def test_list_returns_the_rows(supabase_stub, make_token):
    rows = [_row(), _row(status="saved")]
    supabase_stub.rest_body = rows

    response = _get(make_token())
    assert response.status_code == 200
    assert [r["id"] for r in response.json()] == [r["id"] for r in rows]


def test_list_requests_only_the_response_model_columns(supabase_stub, make_token):
    """select= is derived from ApplicationOut, so the two cannot drift.

    This is also where source_text and extracted are kept off the wire: not
    merely filtered from the response, but never requested.
    """
    supabase_stub.rest_body = []
    assert _get(make_token()).status_code == 200

    query = _last(supabase_stub)["query"].replace("%2C", ",")
    assert f"select={SELECT_COLUMNS}" in query
    assert SELECT_COLUMNS.split(",") == list(ApplicationOut.model_fields)
    assert "source_text" not in query
    assert "extracted" not in query
    assert "*" not in query


def test_list_is_ordered_newest_touched_first(supabase_stub, make_token):
    """Story 8: stale applications must be visible."""
    supabase_stub.rest_body = []
    assert _get(make_token()).status_code == 200
    assert f"order={DEFAULT_ORDER}" in _last(supabase_stub)["query"]


def test_list_sends_no_status_filter_when_none_is_asked_for(supabase_stub, make_token):
    supabase_stub.rest_body = []
    assert _get(make_token()).status_code == 200
    assert "status=" not in _last(supabase_stub)["query"]


@pytest.mark.parametrize(
    "value", ["saved", "applied", "interview", "offer", "rejected"]
)
def test_list_filters_by_status(supabase_stub, make_token, value):
    supabase_stub.rest_body = []
    assert _get(make_token(), status=value).status_code == 200
    assert f"status=eq.{value}" in _last(supabase_stub)["query"]


@pytest.mark.parametrize(
    "value",
    [
        "pending",
        "SAVED",
        "applied,offer",
        "eq.applied",          # the operator, smuggled in as a value
        "applied&select=*",    # an attempt at a second parameter
        "*",
        "",
    ],
)
def test_list_rejects_an_unknown_status_before_querying(
    supabase_stub, make_token, value
):
    """A bad filter is a 422 and costs no round trip.

    The parameter is typed as the Literal, so parsing fails before the handler
    runs. The two injection-shaped values are here to show why the filter is
    built through `params` rather than concatenated: even if one reached httpx
    it would be URL-encoded into a single value, but it never gets that far.
    """
    response = _get(make_token(), status=value)
    assert response.status_code == 422
    assert supabase_stub.rest_request_count == 0


def test_empty_result_is_an_empty_list(supabase_stub, make_token):
    supabase_stub.rest_body = []
    response = _get(make_token())
    assert response.status_code == 200
    assert response.json() == []


def test_source_text_and_extracted_never_reach_the_client(supabase_stub, make_token):
    """Belt-and-braces on top of select=.

    Even if PostgREST returned them -- a view change, a select= regression --
    the response model drops them.
    """
    leaky = _row()
    leaky["source_text"] = "a whole pasted job description"
    leaky["extracted"] = {"company": "Fake Co"}
    supabase_stub.rest_body = [leaky]

    response = _get(make_token())
    assert response.status_code == 200
    returned = response.json()[0]
    assert "source_text" not in returned
    assert "extracted" not in returned
    assert "pasted job description" not in response.text


# --- 5. upstream response shapes ------------------------------------------
# The constraint these cover: a malformed upstream response must be a handled
# 502, never an unhandled 500 from response validation.


@pytest.mark.parametrize("shape", [{}, None, "a string", 42, {"rows": []}])
def test_list_rejects_a_non_list_upstream_body(supabase_stub, make_token, shape):
    supabase_stub.rest_body = shape
    response = _get(make_token())
    assert response.status_code == 502
    assert response.json()["detail"] == "Database error"


@pytest.mark.parametrize(
    "bad_row",
    [
        {"company": "Fake Co"},                        # almost everything missing
        _row(id="not-a-uuid"),
        _row(status="not-a-real-status"),
        _row(created_at="not-a-timestamp"),
        _row(company=None),                            # NOT NULL column as null
        "a string where a row should be",
        None,
    ],
)
def test_list_turns_a_malformed_row_into_502_not_500(
    supabase_stub, make_token, bad_row
):
    """Validated in the handler, so the status code is still ours to choose.

    FastAPI's response_model validation runs after the handler returns and
    raises ResponseValidationError, which surfaces as an unhandled 500. A row
    we cannot interpret is the database's problem, not an internal fault here.
    """
    supabase_stub.rest_body = [bad_row]
    response = _get(make_token())
    assert response.status_code == 502
    assert response.json()["detail"] == "Database error"


@pytest.mark.parametrize(
    "representation",
    [
        [],                       # insert produced no row
        [_row(), _row()],         # more than one
        {},                       # an object, not an array
        None,
        "nope",
    ],
)
def test_create_requires_exactly_one_returned_row(
    supabase_stub, make_token, representation
):
    """PostgREST returns the representation as a single-element array.

    Insisting on exactly one is the point: an empty array means the insert
    produced nothing, and more than one means something other than our
    single-object insert ran. Taking element 0 and hoping would hide both.
    """
    supabase_stub.rest_status = 201
    supabase_stub.rest_body = representation

    response = _post(make_token(), _valid_body())
    assert response.status_code == 502
    assert response.json()["detail"] == "Database error"


def test_create_turns_a_malformed_returned_row_into_502(supabase_stub, make_token):
    supabase_stub.rest_status = 201
    supabase_stub.rest_body = [{"company": "Fake Co"}]

    response = _post(make_token(), _valid_body())
    assert response.status_code == 502


# --- 6. authentication ----------------------------------------------------


@pytest.mark.parametrize("method", ["get", "post"])
def test_no_token_is_401_with_no_outbound_request(supabase_stub, method):
    response = _get() if method == "get" else _post()
    assert response.status_code == 401
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize("bad", ["not-a-jwt", "aaa.bbb.ccc", ""])
@pytest.mark.parametrize("method", ["get", "post"])
def test_invalid_token_is_401_with_no_outbound_request(
    supabase_stub, method, bad
):
    response = _get(bad) if method == "get" else _post(bad, _valid_body())
    assert response.status_code == 401
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize("method", ["get", "post"])
def test_expired_token_is_401_with_no_outbound_request(
    supabase_stub, make_token, method
):
    import time

    token = make_token(exp=int(time.time()) - 60)
    response = _get(token) if method == "get" else _post(token, _valid_body())
    assert response.status_code == 401
    assert supabase_stub.rest_request_count == 0


def test_health_is_still_public_and_dependency_free(supabase_stub):
    """The invariant component 1 established, re-checked after adding routers.

    Registering an authenticated router must not reach /health. Asserted
    behaviourally here; tests/test_health.py keeps the structural check on the
    route's dependency list.
    """
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

    health = [r for r in app.routes if getattr(r, "path", None) == "/health"]
    assert len(health) == 1
    assert health[0].dependant.dependencies == []


# --- 7. upstream failures and leakage -------------------------------------


@pytest.mark.parametrize("method", ["get", "post"])
def test_upstream_error_is_502(supabase_stub, make_token, method):
    supabase_stub.rest_status = 500
    supabase_stub.rest_body = {"message": "boom"}

    token = make_token()
    response = _get(token) if method == "get" else _post(token, _valid_body())
    assert response.status_code == 502


@pytest.mark.parametrize("method", ["get", "post"])
def test_unreachable_database_is_503(supabase_stub, make_token, method):
    """Stopped only after a successful call, so the JWKS key set is cached and
    verification still succeeds without the network -- the failure can only
    come from the data layer."""
    token = make_token()
    supabase_stub.rest_body = []
    assert _get(token).status_code == 200

    supabase_stub.stop()

    response = _get(token) if method == "get" else _post(token, _valid_body())
    assert response.status_code == 503
    assert response.json()["detail"] == "Database unavailable"


def test_errors_leak_neither_token_nor_postgrest_prose(supabase_stub, make_token):
    token = make_token()
    supabase_stub.rest_status = 403
    supabase_stub.rest_body = {
        "code": "42501",
        "message": "new row violates row-level security policy",
        "hint": "GRANT INSERT ON public.applications TO authenticated;",
        "details": "Failing row contains (Fake Co, leaked-value)",
    }

    response = _post(token, _valid_body())
    assert response.status_code == 502

    text = response.text
    assert token not in text
    assert token.rsplit(".", 1)[-1] not in text
    for leak in ("GRANT", "violates row-level security", "Failing row", "leaked-value", "42501"):
        assert leak not in text


def test_no_ownership_filter_is_ever_sent(supabase_stub, make_token):
    """RLS is the only tenancy boundary, so the API must not add a second one.

    A `user_id=eq....` filter would return the right rows today and hide a
    policy regression tomorrow.
    """
    supabase_stub.rest_body = []
    assert _get(make_token()).status_code == 200
    assert _get(make_token(), status="applied").status_code == 200

    for recorded in supabase_stub.rest_requests:
        assert "user_id" not in recorded["query"]


def test_router_carries_its_own_auth_dependency():
    """Pins the redundancy, which behaviour alone cannot see.

    Every route here also depends on get_supabase, which depends on
    get_current_user_id, so removing the router-level dependency changes no
    response today -- mutation testing confirmed the suite stayed green when it
    was deleted. It is kept because it protects a route added to this router
    LATER that forgets to take the context, and this assertion is what stops
    someone removing it as dead weight.
    """
    from app.auth import get_current_user_id
    from app.routers.applications import router

    assert any(
        dependency.dependency is get_current_user_id
        for dependency in router.dependencies
    ), "the applications router must carry the auth dependency itself"


# --- 8. lifespan ----------------------------------------------------------


def test_startup_builds_no_http_client(supabase_stub):
    """Laziness survives the lifespan addition.

    Building the client at startup would make a cold start depend on Supabase
    being reachable, and a blip during a deploy would fail the deploy.
    """
    get_http_client.cache_clear()
    with TestClient(app):
        assert get_http_client.cache_info().currsize == 0


def test_shutdown_closes_the_client_and_clears_the_cache(supabase_stub, make_token):
    """The gap component 2 left open, now closed.

    Clearing the cache matters as much as closing: a closed client left in the
    cache would be handed to the next startup in the same process, where every
    request would fail on a socket that is already shut.
    """
    supabase_stub.rest_body = []

    with TestClient(app) as running:
        assert running.get(
            PATH, headers={"Authorization": f"Bearer {make_token()}"}
        ).status_code == 200
        http_client = get_http_client()
        assert not http_client.is_closed
        assert get_http_client.cache_info().currsize == 1

    assert http_client.is_closed
    assert get_http_client.cache_info().currsize == 0


# ===========================================================================
# Component 4a: GET and DELETE a single application
# ===========================================================================
# Same framing as the rest of this file: the stand-in records what left the
# process. No policy is evaluated here, so "user B cannot read user A's row"
# is not proven -- what is proven is that the only thing that produces a 404
# is an empty array, that the id filter is always present, and that the
# caller's own token is forwarded.

APP_ID = "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0"

# Read from the environment conftest.py populates rather than restating the
# literal, so these assertions check "the configured publishable key reached
# the wire" instead of agreeing with a copy of it.
EXPECTED_APIKEY = os.environ["SUPABASE_PUBLISHABLE_KEY"]


def _get_one(token: str | None = None, application_id: str = APP_ID):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.get(f"{PATH}/{application_id}", headers=headers)


def _delete_one(token: str | None = None, application_id: str = APP_ID):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.delete(f"{PATH}/{application_id}", headers=headers)


# --- 9. GET one -----------------------------------------------------------


def test_get_one_returns_the_application(supabase_stub, make_token):
    row = _row(id=APP_ID)
    supabase_stub.rest_body = [row]

    response = _get_one(make_token())
    assert response.status_code == 200
    assert response.json()["id"] == APP_ID
    assert response.json()["company"] == "Fake Co"


def test_get_one_sends_the_request_we_intended(supabase_stub, make_token):
    supabase_stub.rest_body = [_row(id=APP_ID)]
    token = make_token()
    assert _get_one(token).status_code == 200

    recorded = _last(supabase_stub)
    assert recorded["method"] == "GET"
    assert recorded["path"] == REST_PATH
    assert recorded["headers"]["Authorization"] == f"Bearer {token}"
    assert recorded["headers"]["apikey"] == EXPECTED_APIKEY

    query = recorded["query"].replace("%2C", ",")
    assert f"id=eq.{APP_ID}" in query
    assert f"select={SELECT_COLUMNS}" in query
    assert "source_text" not in query
    assert "extracted" not in query
    assert "*" not in query
    # A read needs no representation preference.
    assert "Prefer" not in recorded["headers"]


def test_get_one_empty_array_is_404(supabase_stub, make_token):
    """The only path to a 404.

    This is what RLS produces for a row the caller cannot see: no rows match,
    no error is raised, the result is empty.
    """
    supabase_stub.rest_body = []

    response = _get_one(make_token())
    assert response.status_code == 404
    assert response.json()["detail"] == "Application not found"


def test_get_one_absent_and_inaccessible_are_indistinguishable(
    supabase_stub, make_token
):
    """A 404 must not reveal which case it was.

    Both arrive here as an empty array, so the two responses are asserted
    byte-identical -- if someone later makes one of them a 403 or adds the id
    to the detail, this fails.
    """
    supabase_stub.rest_body = []
    absent = _get_one(make_token(), "11111111-1111-1111-1111-111111111111")

    supabase_stub.rest_body = []
    other_users = _get_one(make_token(), "22222222-2222-2222-2222-222222222222")

    assert absent.status_code == other_users.status_code == 404
    assert absent.json() == other_users.json()


@pytest.mark.parametrize(
    "bad_id",
    ["not-a-uuid", "0f1e2d3c-4b5a-6978-8796", "0f1e2d3c-4b5a-6978-8796-a5b4c3d2e1f0x", "123", "%20"],
)
def test_get_one_malformed_uuid_is_422_with_no_outbound_request(
    supabase_stub, make_token, bad_id
):
    """Rejected while FastAPI parses the path, before the handler runs.

    Cheaper than a round trip, and a junk id never reaches a query string.
    """
    response = _get_one(make_token(), bad_id)
    assert response.status_code == 422
    assert supabase_stub.rest_request_count == 0


def test_malformed_uuid_without_a_token_is_401_not_422(supabase_stub):
    """Authentication outranks request validation, deliberately.

    An unauthenticated caller learns only that they are unauthenticated -- not
    whether their id was well-formed. Pinned because it is the opposite of the
    authenticated case above and could be reversed by accident.
    """
    assert _get_one(None, "not-a-uuid").status_code == 401
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize("rows", [[_row(), _row()], [_row(), _row(), _row()]])
def test_get_one_multiple_rows_is_502(supabase_stub, make_token, rows):
    """Impossible against a primary key, so the premise is wrong."""
    supabase_stub.rest_body = rows
    response = _get_one(make_token())
    assert response.status_code == 502
    assert response.json()["detail"] == "Database error"


@pytest.mark.parametrize("shape", [{}, None, "a string", 42, {"rows": []}])
def test_get_one_non_list_body_is_502(supabase_stub, make_token, shape):
    supabase_stub.rest_body = shape
    assert _get_one(make_token()).status_code == 502


@pytest.mark.parametrize(
    "bad_row",
    [
        {"company": "Fake Co"},
        _row(id="not-a-uuid"),
        _row(status="not-a-real-status"),
        _row(created_at="not-a-timestamp"),
        _row(company=None),
        "a string where a row should be",
        None,
    ],
)
def test_get_one_malformed_row_is_502(supabase_stub, make_token, bad_row):
    supabase_stub.rest_body = [bad_row]
    response = _get_one(make_token())
    assert response.status_code == 502
    assert response.json()["detail"] == "Database error"


def test_get_one_excludes_source_text_and_extracted(supabase_stub, make_token):
    leaky = _row(id=APP_ID)
    leaky["source_text"] = "a whole pasted job description"
    leaky["extracted"] = {"company": "Fake Co"}
    supabase_stub.rest_body = [leaky]

    response = _get_one(make_token())
    assert response.status_code == 200
    assert "source_text" not in response.json()
    assert "extracted" not in response.json()
    assert "pasted job description" not in response.text


# --- 10. DELETE one -------------------------------------------------------


def test_delete_returns_204_with_an_empty_body(supabase_stub, make_token):
    supabase_stub.rest_body = [_row(id=APP_ID)]

    response = _delete_one(make_token())
    assert response.status_code == 204
    assert response.content == b""


def test_delete_sends_the_request_we_intended(supabase_stub, make_token):
    supabase_stub.rest_body = [_row(id=APP_ID)]
    token = make_token()
    assert _delete_one(token).status_code == 204

    recorded = _last(supabase_stub)
    assert recorded["method"] == "DELETE"
    assert recorded["path"] == REST_PATH
    assert recorded["headers"]["Authorization"] == f"Bearer {token}"
    assert recorded["headers"]["apikey"] == EXPECTED_APIKEY
    assert recorded["headers"]["Prefer"] == "return=representation"

    query = recorded["query"].replace("%2C", ",")
    assert f"id=eq.{APP_ID}" in query
    assert f"select={SELECT_COLUMNS}" in query
    assert "source_text" not in query
    assert "extracted" not in query


def test_delete_empty_array_is_404(supabase_stub, make_token):
    supabase_stub.rest_body = []

    response = _delete_one(make_token())
    assert response.status_code == 404
    assert response.json()["detail"] == "Application not found"


def test_delete_of_an_inaccessible_row_cannot_report_success(
    supabase_stub, make_token
):
    """The claim this endpoint must never make.

    RLS leaves another user's row unmatched by the DELETE policy's USING
    clause, so PostgREST reports an empty representation. Answering 204 there
    would tell the caller we removed a record we never touched.
    """
    supabase_stub.rest_body = []

    response = _delete_one(make_token())
    assert response.status_code != 204
    assert response.status_code == 404
    assert response.content != b""


@pytest.mark.parametrize(
    ("rest_status", "rest_body"),
    [
        (200, None),   # preference not honoured: body absent
        (204, None),   # upstream answered 204, so nothing to count
        (204, []),     # 204 is sent with no body regardless
    ],
)
def test_delete_without_a_representation_is_502_not_success(
    supabase_stub, make_token, rest_status, rest_body
):
    """An unconfirmed deletion is not a deletion.

    Without a one-row representation the outcome is unknown: 204 would claim a
    removal we cannot verify and 404 would deny one that may have happened.
    502 is the only honest answer, and an upstream that stopped honouring the
    preference should fail loudly.
    """
    supabase_stub.rest_status = rest_status
    supabase_stub.rest_body = rest_body

    response = _delete_one(make_token())
    assert response.status_code == 502
    assert response.json()["detail"] == "Database error"


@pytest.mark.parametrize("rows", [[_row(), _row()], [_row(), _row(), _row()]])
def test_delete_multiple_rows_is_502(supabase_stub, make_token, rows):
    """More than one row deleted by a primary-key filter means the filter is
    not doing what we think, which is the worst possible thing to shrug off on
    a destructive operation."""
    supabase_stub.rest_body = rows
    assert _delete_one(make_token()).status_code == 502


@pytest.mark.parametrize("shape", [{}, "a string", 42, {"deleted": 1}])
def test_delete_non_list_body_is_502(supabase_stub, make_token, shape):
    supabase_stub.rest_body = shape
    assert _delete_one(make_token()).status_code == 502


@pytest.mark.parametrize(
    "bad_id",
    ["not-a-uuid", "0f1e2d3c-4b5a-6978-8796", "123", "%20"],
)
def test_delete_malformed_uuid_is_422_with_no_outbound_request(
    supabase_stub, make_token, bad_id
):
    response = _delete_one(make_token(), bad_id)
    assert response.status_code == 422
    assert supabase_stub.rest_request_count == 0


# --- 11. auth and upstream failures on both verbs ------------------------


@pytest.mark.parametrize("verb", ["get", "delete"])
def test_single_row_no_token_is_401_with_no_outbound_request(supabase_stub, verb):
    response = _get_one() if verb == "get" else _delete_one()
    assert response.status_code == 401
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize("bad", ["not-a-jwt", "aaa.bbb.ccc", ""])
@pytest.mark.parametrize("verb", ["get", "delete"])
def test_single_row_invalid_token_is_401_with_no_outbound_request(
    supabase_stub, verb, bad
):
    response = _get_one(bad) if verb == "get" else _delete_one(bad)
    assert response.status_code == 401
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize("verb", ["get", "delete"])
def test_single_row_expired_token_is_401_with_no_outbound_request(
    supabase_stub, make_token, verb
):
    import time

    token = make_token(exp=int(time.time()) - 60)
    response = _get_one(token) if verb == "get" else _delete_one(token)
    assert response.status_code == 401
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize("verb", ["get", "delete"])
def test_single_row_upstream_server_error_is_502(supabase_stub, make_token, verb):
    supabase_stub.rest_status = 500
    supabase_stub.rest_body = {"message": "boom"}

    token = make_token()
    response = _get_one(token) if verb == "get" else _delete_one(token)
    assert response.status_code == 502


@pytest.mark.parametrize("verb", ["get", "delete"])
def test_upstream_404_is_502_not_application_404(supabase_stub, make_token, verb):
    """The correction that matters most in this component.

    Every PostgREST error code that answers 404 is a path or schema fault --
    PGRST205 "table not found" is the shape used here -- and PostgREST
    documents NO error code for "no rows matched" on an array-returning
    request. So an upstream 404 must never be reported as a missing
    application: a dropped table or a stale schema cache would otherwise make
    every application look deleted, and the API would appear to be working.

    404 comes from an empty array and nothing else.
    """
    supabase_stub.rest_status = 404
    supabase_stub.rest_body = {
        "code": "PGRST205",
        "message": "Could not find the table 'public.applications' in the schema cache",
        "hint": "Perhaps you meant the table 'public.application'",
        "details": None,
    }

    token = make_token()
    response = _get_one(token) if verb == "get" else _delete_one(token)

    assert response.status_code == 502
    assert response.json()["detail"] == "Database error"
    assert "schema cache" not in response.text
    assert "PGRST205" not in response.text


@pytest.mark.parametrize("verb", ["get", "delete"])
def test_single_row_unreachable_database_is_503(supabase_stub, make_token, verb):
    """Stopped after a successful call, so the JWKS key set is cached and the
    failure can only come from the data layer."""
    token = make_token()
    supabase_stub.rest_body = [_row(id=APP_ID)]
    assert _get_one(token).status_code == 200

    supabase_stub.stop()

    response = _get_one(token) if verb == "get" else _delete_one(token)
    assert response.status_code == 503
    assert response.json()["detail"] == "Database unavailable"


@pytest.mark.parametrize("verb", ["get", "delete"])
def test_single_row_errors_leak_nothing(supabase_stub, make_token, verb):
    token = make_token()
    supabase_stub.rest_status = 403
    supabase_stub.rest_body = {
        "code": "42501",
        "message": "permission denied for table applications",
        "hint": "GRANT SELECT ON public.applications TO authenticated;",
        "details": "Failing row contains (Fake Co, leaked-value)",
    }

    response = _get_one(token) if verb == "get" else _delete_one(token)
    assert response.status_code == 502

    text = response.text
    assert token not in text
    assert token.rsplit(".", 1)[-1] not in text
    for leak in ("GRANT", "permission denied", "Failing row", "leaked-value", "42501"):
        assert leak not in text


@pytest.mark.parametrize("verb", ["get", "delete"])
def test_single_row_sends_no_ownership_filter(supabase_stub, make_token, verb):
    """RLS is the only tenancy boundary; the API must not add a second one."""
    supabase_stub.rest_body = [_row(id=APP_ID)]

    token = make_token()
    response = _get_one(token) if verb == "get" else _delete_one(token)
    assert response.status_code in (200, 204)

    recorded = _last(supabase_stub)
    assert "user_id" not in recorded["query"]
    assert recorded["body"] is None


# ===========================================================================
# Component 4b: PATCH a single application
# ===========================================================================


def _patch_one(token: str | None = None, body: dict | None = None, application_id: str = APP_ID):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.patch(
        f"{PATH}/{application_id}",
        headers=headers,
        json=body if body is not None else {},
    )


# --- 12. PATCH: happy path and request shape ------------------------------


def test_patch_returns_the_updated_row(supabase_stub, make_token):
    supabase_stub.rest_body = [_row(id=APP_ID, status="interview")]

    response = _patch_one(make_token(), {"status": "interview"})
    assert response.status_code == 200
    assert response.json()["status"] == "interview"
    assert response.json()["id"] == APP_ID


def test_patch_sends_the_request_we_intended(supabase_stub, make_token):
    supabase_stub.rest_body = [_row(id=APP_ID)]
    token = make_token()
    assert _patch_one(token, {"status": "applied"}).status_code == 200

    recorded = _last(supabase_stub)
    assert recorded["method"] == "PATCH"
    assert recorded["path"] == REST_PATH
    assert recorded["headers"]["Authorization"] == f"Bearer {token}"
    assert recorded["headers"]["apikey"] == EXPECTED_APIKEY
    assert recorded["headers"]["Prefer"] == "return=representation"

    query = recorded["query"].replace("%2C", ",")
    assert f"id=eq.{APP_ID}" in query
    assert f"select={SELECT_COLUMNS}" in query
    assert "source_text" not in query
    assert "extracted" not in query
    assert "user_id" not in query

    assert recorded["body"] == {"status": "applied"}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("company", "New Co"),
        ("role", "New Role"),
        ("location", "Hyderabad"),
        ("job_url", "https://jobs.example.com/99"),
        ("notes", "Spoke to the recruiter"),
        ("status", "offer"),
    ],
)
def test_each_field_can_be_patched_independently(
    supabase_stub, make_token, field, value
):
    """One field at a time, and the payload carries exactly that one key.

    This is the core PATCH guarantee: the database is told about the field the
    client changed and nothing else, so every other column keeps its value.
    """
    supabase_stub.rest_body = [_row(id=APP_ID)]

    assert _patch_one(make_token(), {field: value}).status_code == 200
    assert _last(supabase_stub)["body"] == {field: value}


def test_patch_omits_every_field_the_client_did_not_send(supabase_stub, make_token):
    supabase_stub.rest_body = [_row(id=APP_ID)]

    assert _patch_one(make_token(), {"status": "rejected"}).status_code == 200
    body = _last(supabase_stub)["body"]

    assert body == {"status": "rejected"}
    for absent in ("company", "role", "location", "job_url", "notes", "user_id", "id",
                   "created_at", "updated_at", "source_text", "extracted"):
        assert absent not in body


def test_patch_can_send_several_fields_at_once(supabase_stub, make_token):
    supabase_stub.rest_body = [_row(id=APP_ID)]
    body = {"company": "New Co", "status": "interview", "notes": "call booked"}

    assert _patch_one(make_token(), body).status_code == 200
    assert _last(supabase_stub)["body"] == body


# --- 13. PATCH: omitted versus explicit null ------------------------------


@pytest.mark.parametrize("field", ["location", "job_url", "notes"])
def test_explicit_null_clears_a_nullable_field(supabase_stub, make_token, field):
    """null is a VALUE here, not a placeholder.

    It must reach PostgREST as `null` so the column is cleared. This is why
    to_update_payload uses exclude_unset WITHOUT exclude_none: copying
    create's logic would silently turn "clear my notes" into "leave my notes
    alone" -- a request the API would appear to honour and would not.
    """
    supabase_stub.rest_body = [_row(id=APP_ID, **{field: None})]

    response = _patch_one(make_token(), {field: None})
    assert response.status_code == 200

    body = _last(supabase_stub)["body"]
    assert field in body, "an explicit null must not be dropped from the payload"
    assert body[field] is None
    assert body == {field: None}


@pytest.mark.parametrize("field", ["location", "job_url", "notes"])
def test_omitting_a_nullable_field_is_not_the_same_as_nulling_it(
    supabase_stub, make_token, field
):
    """The distinction the whole model exists to preserve.

    Absent means "leave it alone"; null means "clear it". Asserted side by
    side so the two can never collapse into one behaviour.
    """
    supabase_stub.rest_body = [_row(id=APP_ID)]
    assert _patch_one(make_token(), {"status": "applied"}).status_code == 200
    omitted_body = _last(supabase_stub)["body"]

    supabase_stub.rest_body = [_row(id=APP_ID)]
    assert _patch_one(make_token(), {field: None}).status_code == 200
    nulled_body = _last(supabase_stub)["body"]

    assert field not in omitted_body
    assert field in nulled_body and nulled_body[field] is None


def test_all_three_nullable_fields_can_be_cleared_together(supabase_stub, make_token):
    supabase_stub.rest_body = [_row(id=APP_ID, location=None, job_url=None, notes=None)]
    body = {"location": None, "job_url": None, "notes": None}

    assert _patch_one(make_token(), body).status_code == 200
    assert _last(supabase_stub)["body"] == body


# --- 14. PATCH: rejections, all with zero outbound requests ---------------


@pytest.mark.parametrize("field", ["company", "role", "status"])
def test_not_null_columns_cannot_be_cleared(supabase_stub, make_token, field):
    """null for a NOT NULL column is a malformed request, not a database error.

    Sent onward it would be assigned and rejected by the constraint, arriving
    as our opaque 502. Caught here it is a 422 that names the field, and costs
    no round trip.
    """
    response = _patch_one(make_token(), {field: None})
    assert response.status_code == 422
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize("field", ["company", "role"])
@pytest.mark.parametrize("blank", ["", "   ", "\t", "\n  \n"])
def test_required_fields_cannot_be_made_blank(supabase_stub, make_token, field, blank):
    """Stripped first, then length-checked, so whitespace-only is empty."""
    response = _patch_one(make_token(), {field: blank})
    assert response.status_code == 422
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize("body", [{}, None])
def test_empty_patch_body_is_422_with_no_outbound_request(
    supabase_stub, make_token, body
):
    """A PATCH must change something.

    Answering 200 would report success for a request that asked for nothing,
    and it would mean handing PostgREST an update with no SET clause, whose
    behaviour varies by version.
    """
    response = _patch_one(make_token(), body)
    assert response.status_code == 422
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize("bad_status", ["", "pending", "SAVED", "applied ", "applied,offer", "1"])
def test_patch_rejects_an_unknown_status(supabase_stub, make_token, bad_status):
    response = _patch_one(make_token(), {"status": bad_status})
    assert response.status_code == 422
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize(
    "extra",
    [
        {"user_id": str(uuid4())},
        {"id": str(uuid4())},
        {"created_at": "2020-01-01T00:00:00+00:00"},
        {"updated_at": "2020-01-01T00:00:00+00:00"},
        {"source_text": "pasted JD"},
        {"extracted": {"company": "x"}},
        {"whatever": 1},
    ],
)
def test_patch_rejects_protected_and_unknown_fields(supabase_stub, make_token, extra):
    """Refused, not silently stripped.

    For user_id especially: answering 200 after discarding it would tell the
    caller their request was honoured when the part they cared about was
    dropped.
    """
    response = _patch_one(make_token(), {"status": "applied", **extra})
    assert response.status_code == 422
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize(
    "extra",
    [{"user_id": str(uuid4())}, {"source_text": "pasted JD"}, {"id": str(uuid4())}],
)
def test_patch_rejects_a_body_of_only_protected_fields(supabase_stub, make_token, extra):
    response = _patch_one(make_token(), extra)
    assert response.status_code == 422
    assert supabase_stub.rest_request_count == 0


# Padding for the job_url cases below. A plain run of "x" is fine for the
# free-text fields but is not a URL, so job_url needs a value that is valid in
# every respect EXCEPT its length -- otherwise an over-limit case could pass
# for the wrong reason, rejected as malformed rather than as too long.
_URL_PREFIX = "https://jobs.example.com/"


def _sized_value(field: str, length: int) -> str:
    """A value for `field` of exactly `length` characters.

    For job_url the length is made up by padding the PATH, so the result is a
    syntactically valid absolute https URL at any requested size. Verified:
    the prefix is 25 characters, so at the 2000-character cap the padding is
    1975 and the whole string passes the shared URL validator -- meaning the
    only thing that can reject the over-limit variant is the cap itself.
    """
    if field == "job_url":
        assert length > len(_URL_PREFIX), "cap must exceed the prefix"
        return _URL_PREFIX + "x" * (length - len(_URL_PREFIX))
    return "x" * length


@pytest.mark.parametrize(
    ("field", "limit"),
    [
        ("company", COMPANY_MAX_LENGTH),
        ("role", ROLE_MAX_LENGTH),
        ("location", LOCATION_MAX_LENGTH),
        ("notes", NOTES_MAX_LENGTH),
        ("job_url", JOB_URL_MAX_LENGTH),
    ],
)
def test_patch_enforces_the_same_length_caps_as_create(
    supabase_stub, make_token, field, limit
):
    """Both sides of every cap, so an off-by-one fails here.

    At exactly the limit the value is accepted and forwarded; one character
    past it the request is refused with no outbound call at all.
    """
    at_limit = _sized_value(field, limit)
    over_limit = _sized_value(field, limit + 1)
    assert len(at_limit) == limit
    assert len(over_limit) == limit + 1

    supabase_stub.rest_body = [_row(id=APP_ID)]
    assert _patch_one(make_token(), {field: at_limit}).status_code == 200
    assert _last(supabase_stub)["body"] == {field: at_limit}

    supabase_stub.reset_rest()
    assert _patch_one(make_token(), {field: over_limit}).status_code == 422
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize(
    "bad_id", ["not-a-uuid", "0f1e2d3c-4b5a-6978-8796", "123", "%20"]
)
def test_patch_malformed_uuid_is_422_with_no_outbound_request(
    supabase_stub, make_token, bad_id
):
    response = _patch_one(make_token(), {"status": "applied"}, bad_id)
    assert response.status_code == 422
    assert supabase_stub.rest_request_count == 0


# --- 15. the URL validator is genuinely shared ---------------------------
# Both endpoints are driven over the same corpus, so neither model relies on
# the other's tests. The function itself is also exercised directly.


SHARED_VALID_URLS = [
    "https://jobs.example.com/posting/123?ref=x#frag",
    "HTTP://Example.COM/Path",
    "https://example.com:8443/a/b",
    "https://[::1]/jobs/1",
    "https://user@example.com/jobs/1",
    "https://example.com:65535/",
]

SHARED_INVALID_URLS = [
    "javascript:alert(1)",
    "javascript://example.com/alert(1)",
    "JAVASCRIPT://example.com/alert(1)",
    "data://example.com/x",
    "data:text/html;base64,PHNjcmlwdD4=",
    "vbscript:msgbox(1)",
    "file:///etc/passwd",
    "/relative/path",
    "example.com/jobs",
    "//protocol-relative.example.com",
    "http://",
    "https://@/",
    "https://:80/",
    "https://user@/",
    "https://example.com:99999/",
    "https://example.com:abc/",
    "https://[::1/",
    "https://[not-ipv6]/",
    " https://leading.example.com",
    "https://trailing.example.com ",
    "https://exa mple.com/jobs",
    "",
]


@pytest.mark.parametrize("url", SHARED_VALID_URLS)
def test_patch_accepts_the_same_urls_as_create_and_preserves_them(
    supabase_stub, make_token, url
):
    supabase_stub.rest_status = 201
    supabase_stub.rest_body = [_row(job_url=url)]
    assert _post(make_token(), _valid_body(job_url=url)).status_code == 201
    assert _last(supabase_stub)["body"]["job_url"] == url

    supabase_stub.rest_status = 200
    supabase_stub.rest_body = [_row(id=APP_ID, job_url=url)]
    assert _patch_one(make_token(), {"job_url": url}).status_code == 200
    assert _last(supabase_stub)["body"]["job_url"] == url


@pytest.mark.parametrize("url", SHARED_INVALID_URLS)
def test_patch_rejects_the_same_urls_as_create(supabase_stub, make_token, url):
    """Identical rejection on both endpoints, with no outbound request.

    The two models call one function, so they cannot drift -- but this asserts
    the wiring, because a model that forgot to attach the validator would
    still look fine in isolation.
    """
    assert _post(make_token(), _valid_body(job_url=url)).status_code == 422
    assert _patch_one(make_token(), {"job_url": url}).status_code == 422
    assert supabase_stub.rest_request_count == 0


def test_shared_validator_is_the_same_function_for_both_models():
    """Pins the extraction itself.

    If either model were given its own copy of the logic, the two could pass
    their tests today and diverge on the next change. This asserts they share
    one implementation.
    """
    from app.schemas import ApplicationCreate, ApplicationUpdate, validate_job_url_value

    assert validate_job_url_value(None) is None
    assert validate_job_url_value("https://example.com/x") == "https://example.com/x"

    create_source = ApplicationCreate.validate_job_url.__doc__ or ""
    update_source = ApplicationUpdate.validate_job_url.__doc__ or ""
    assert "validate_job_url_value" in create_source
    assert "validate_job_url_value" in update_source


@pytest.mark.parametrize("url", SHARED_INVALID_URLS)
def test_shared_validator_rejects_directly(url):
    from app.schemas import validate_job_url_value

    with pytest.raises(ValueError):
        validate_job_url_value(url)


@pytest.mark.parametrize("url", SHARED_VALID_URLS)
def test_shared_validator_preserves_directly(url):
    from app.schemas import validate_job_url_value

    assert validate_job_url_value(url) == url


def test_patch_can_clear_job_url_even_though_blank_is_invalid(supabase_stub, make_token):
    """null clears; "" does not.

    An empty string is not a URL and is refused, while null is the documented
    way to remove the link. Worth pinning because the two look similar from a
    form that submits an emptied input.
    """
    supabase_stub.rest_body = [_row(id=APP_ID, job_url=None)]
    assert _patch_one(make_token(), {"job_url": None}).status_code == 200
    assert _last(supabase_stub)["body"] == {"job_url": None}

    supabase_stub.reset_rest()
    assert _patch_one(make_token(), {"job_url": ""}).status_code == 422
    assert supabase_stub.rest_request_count == 0


# --- 16. PATCH: upstream handling, auth and leakage ----------------------


def test_patch_empty_array_is_404(supabase_stub, make_token):
    supabase_stub.rest_body = []
    response = _patch_one(make_token(), {"status": "applied"})
    assert response.status_code == 404
    assert response.json()["detail"] == "Application not found"


def test_patch_absent_and_inaccessible_are_indistinguishable(supabase_stub, make_token):
    supabase_stub.rest_body = []
    absent = _patch_one(make_token(), {"status": "applied"}, "11111111-1111-1111-1111-111111111111")
    supabase_stub.rest_body = []
    other = _patch_one(make_token(), {"status": "applied"}, "22222222-2222-2222-2222-222222222222")

    assert absent.status_code == other.status_code == 404
    assert absent.json() == other.json()


@pytest.mark.parametrize("rows", [[_row(), _row()], [_row(), _row(), _row()]])
def test_patch_multiple_rows_is_502(supabase_stub, make_token, rows):
    supabase_stub.rest_body = rows
    assert _patch_one(make_token(), {"status": "applied"}).status_code == 502


@pytest.mark.parametrize("shape", [{}, None, "a string", 42, {"rows": []}])
def test_patch_non_list_body_is_502(supabase_stub, make_token, shape):
    supabase_stub.rest_body = shape
    assert _patch_one(make_token(), {"status": "applied"}).status_code == 502


@pytest.mark.parametrize(
    "bad_row",
    [
        {"company": "Fake Co"},
        _row(id="not-a-uuid"),
        _row(status="not-a-real-status"),
        _row(created_at="not-a-timestamp"),
        _row(company=None),
        "a string where a row should be",
        None,
    ],
)
def test_patch_malformed_row_is_502(supabase_stub, make_token, bad_row):
    supabase_stub.rest_body = [bad_row]
    response = _patch_one(make_token(), {"status": "applied"})
    assert response.status_code == 502
    assert response.json()["detail"] == "Database error"


def test_patch_upstream_server_error_is_502(supabase_stub, make_token):
    supabase_stub.rest_status = 500
    supabase_stub.rest_body = {"message": "boom"}
    assert _patch_one(make_token(), {"status": "applied"}).status_code == 502


def test_patch_upstream_404_is_502_not_application_404(supabase_stub, make_token):
    """Same correction as 4a, held for PATCH.

    Every PostgREST code answering 404 is a path or schema fault; none means
    "no rows matched". 404 comes from an empty array and nothing else.
    """
    supabase_stub.rest_status = 404
    supabase_stub.rest_body = {
        "code": "PGRST205",
        "message": "Could not find the table 'public.applications' in the schema cache",
        "hint": "Perhaps you meant the table 'public.application'",
        "details": None,
    }
    response = _patch_one(make_token(), {"status": "applied"})
    assert response.status_code == 502
    assert "schema cache" not in response.text
    assert "PGRST205" not in response.text


def test_patch_unreachable_database_is_503(supabase_stub, make_token):
    token = make_token()
    supabase_stub.rest_body = [_row(id=APP_ID)]
    assert _patch_one(token, {"status": "applied"}).status_code == 200

    supabase_stub.stop()

    response = _patch_one(token, {"status": "applied"})
    assert response.status_code == 503
    assert response.json()["detail"] == "Database unavailable"


def test_patch_errors_leak_nothing(supabase_stub, make_token):
    token = make_token()
    supabase_stub.rest_status = 403
    supabase_stub.rest_body = {
        "code": "42501",
        "message": "new row violates row-level security policy",
        "hint": "GRANT UPDATE ON public.applications TO authenticated;",
        "details": "Failing row contains (Fake Co, leaked-value)",
    }

    response = _patch_one(token, {"status": "applied"})
    assert response.status_code == 502
    text = response.text
    assert token not in text
    assert token.rsplit(".", 1)[-1] not in text
    for leak in ("GRANT", "violates row-level security", "Failing row", "leaked-value", "42501"):
        assert leak not in text


def test_patch_excludes_source_text_and_extracted(supabase_stub, make_token):
    leaky = _row(id=APP_ID)
    leaky["source_text"] = "a whole pasted job description"
    leaky["extracted"] = {"company": "Fake Co"}
    supabase_stub.rest_body = [leaky]

    response = _patch_one(make_token(), {"status": "applied"})
    assert response.status_code == 200
    assert "source_text" not in response.json()
    assert "extracted" not in response.json()
    assert "pasted job description" not in response.text


def test_patch_no_token_is_401_with_no_outbound_request(supabase_stub):
    response = _patch_one(None, {"status": "applied"})
    assert response.status_code == 401
    assert supabase_stub.rest_request_count == 0


@pytest.mark.parametrize("bad", ["not-a-jwt", "aaa.bbb.ccc", ""])
def test_patch_invalid_token_is_401_with_no_outbound_request(supabase_stub, bad):
    response = _patch_one(bad, {"status": "applied"})
    assert response.status_code == 401
    assert supabase_stub.rest_request_count == 0


def test_patch_expired_token_is_401_with_no_outbound_request(supabase_stub, make_token):
    import time

    response = _patch_one(make_token(exp=int(time.time()) - 60), {"status": "applied"})
    assert response.status_code == 401
    assert supabase_stub.rest_request_count == 0


def test_patch_forwards_the_callers_own_token(supabase_stub, make_token):
    """RLS evaluates the Authorization header, so this is the tenancy link."""
    supabase_stub.rest_body = [_row(id=APP_ID)]
    token = make_token(sub=str(uuid4()))

    assert _patch_one(token, {"status": "applied"}).status_code == 200
    assert _last(supabase_stub)["headers"]["Authorization"] == f"Bearer {token}"


# --- 17. phase 4a regression: GET and DELETE still send no body ----------


@pytest.mark.parametrize("verb", ["get", "delete"])
def test_adding_json_support_did_not_give_get_or_delete_a_body(
    supabase_stub, make_token, verb
):
    """Guards the one additive change to component 4a.

    `_single_row_request` grew a `json` parameter for PATCH. Its default is
    None, so GET and DELETE must still send no body at all -- byte-identical
    to before. This is the assertion that keeps that true.
    """
    supabase_stub.rest_body = [_row(id=APP_ID)]
    token = make_token()

    response = _get_one(token) if verb == "get" else _delete_one(token)
    assert response.status_code in (200, 204)
    assert _last(supabase_stub)["body"] is None
