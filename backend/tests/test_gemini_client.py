"""Tests for the Gemini HTTP client.

Entirely offline. Every request is served by ``httpx.MockTransport``, so no
socket is opened, no API key is used against a real endpoint and no quota or
charge is incurred. An autouse fixture blocks non-loopback connections for the
whole module, mirroring the network guard already used in ``test_health.py``, so
a future edit that accidentally reaches the real API fails the suite instead of
spending quota.

``MockTransport`` is used rather than monkeypatching our own functions on
purpose: the real request-building code runs, so these tests assert the URL,
headers and body we actually put on the wire. Mocking ``generate_content``
itself would only prove a mock was called.

The client is synchronous, like app/db.py's and like every route handler, so
these are ordinary sync tests with no event loop and no ``pytest-asyncio``.
"""

from __future__ import annotations

import ipaddress
import socket
from typing import Any, Callable

import httpx
import pytest

from app.config import get_settings
from app.gemini import (
    GEMINI_BASE_URL,
    GEMINI_MODEL,
    CONNECT_TIMEOUT,
    READ_TIMEOUT,
    GeminiBadResponse,
    GeminiBlocked,
    GeminiMisconfigured,
    GeminiQuotaExceeded,
    GeminiUnavailable,
    build_payload,
    close_client,
    create_client,
    generate_content,
)

EXPECTED_URL = f"{GEMINI_BASE_URL}/models/{GEMINI_MODEL}:generateContent"

# A marker planted in every fake provider body. If it ever turns up in an
# exception message, the sanitisation has regressed.
PROVIDER_BODY_MARKER = "PROVIDER_BODY_MUST_NOT_LEAK_7f3a"


# ---------------------------------------------------------------------------
# Offline guard
# ---------------------------------------------------------------------------
def _is_loopback(address: Any) -> bool:
    """True if a socket address is loopback (or a local, address-less socket)."""
    try:
        host = address[0]
    except (TypeError, IndexError, KeyError):
        return False
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host in {"localhost", ""}


@pytest.fixture(autouse=True)
def block_outbound_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test in this module that tries to reach a remote host.

    Loopback is left alone so pytest's own machinery is unaffected.
    """
    real_connect = socket.socket.connect

    def guarded(self: socket.socket, address: Any, *args: Any, **kwargs: Any) -> Any:
        if not _is_loopback(address):
            raise AssertionError(f"outbound network call attempted: {address!r}")
        return real_connect(self, address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
Handler = Callable[[httpx.Request], httpx.Response]


def call(
    handler: Handler,
    prompt: str = "hello",
    response_schema: dict[str, Any] | None = None,
) -> str:
    """Run one generate_content call against a mock transport."""
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        return generate_content(
            prompt, client=client, response_schema=response_schema
        )


def ok_response(text: str = "generated text") -> Handler:
    """A well-formed 200 response carrying ``text``."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]}
        )

    return handler


def status_response(status: int) -> Handler:
    """An error response whose body contains the leak marker and a fake key."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            json={
                "error": {
                    "message": (
                        f"{PROVIDER_BODY_MARKER} key="
                        f"{get_settings().gemini_api_key} internal detail"
                    )
                }
            },
        )

    return handler


# ---------------------------------------------------------------------------
# 1-2. build_payload (pure, no transport)
# ---------------------------------------------------------------------------
def test_build_payload_without_schema_sends_only_the_prompt():
    payload = build_payload("a prompt")

    assert payload["contents"][0]["parts"][0]["text"] == "a prompt"
    assert "generationConfig" not in payload


def test_build_payload_with_schema_requests_constrained_json():
    schema = {"type": "object", "properties": {"company": {"type": "string"}}}

    payload = build_payload("a prompt", schema)

    config = payload["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert config["responseSchema"] == schema
    assert payload["contents"][0]["parts"][0]["text"] == "a prompt"


# ---------------------------------------------------------------------------
# 3. URL and method
# ---------------------------------------------------------------------------
def test_request_targets_the_pinned_model_with_post():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return ok_response()(request)

    call(handler)

    assert len(seen) == 1
    assert seen[0].method == "POST"
    assert str(seen[0].url) == EXPECTED_URL
    assert GEMINI_MODEL in str(seen[0].url)


# ---------------------------------------------------------------------------
# 4. API key: header only, never the URL
# ---------------------------------------------------------------------------
def test_create_client_sets_the_api_key_header_and_bounded_timeouts():
    client = create_client()
    try:
        assert client.headers["x-goog-api-key"] == get_settings().gemini_api_key
        assert client.headers["Content-Type"] == "application/json"
        assert client.timeout.connect == CONNECT_TIMEOUT
        assert client.timeout.read == READ_TIMEOUT
        # Idempotent: a second call must not build a second pool.
        assert create_client() is client
    finally:
        close_client()


def test_api_key_never_appears_in_the_request_url():
    api_key = get_settings().gemini_api_key
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return ok_response()(request)

    call(handler)

    assert api_key not in seen[0]
    assert "key=" not in seen[0]
    assert seen[0].startswith("https://")


# ---------------------------------------------------------------------------
# 5. Happy path
# ---------------------------------------------------------------------------
def test_successful_call_returns_the_generated_text():
    assert call(ok_response("Acme Corp")) == "Acme Corp"


# ---------------------------------------------------------------------------
# 6-8. HTTP status mapping
# ---------------------------------------------------------------------------
def test_provider_429_raises_quota_exceeded():
    with pytest.raises(GeminiQuotaExceeded) as exc_info:
        call(status_response(429))

    assert exc_info.value.code == "quota"


@pytest.mark.parametrize("status", [500, 502, 503])
def test_provider_5xx_raises_unavailable(status: int):
    with pytest.raises(GeminiUnavailable):
        call(status_response(status))


def test_read_timeout_raises_unavailable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(GeminiUnavailable) as exc_info:
        call(handler)

    assert exc_info.value.code == "timeout"


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_provider_4xx_raises_misconfigured(status: int):
    with pytest.raises(GeminiMisconfigured) as exc_info:
        call(status_response(status))

    assert exc_info.value.code == f"http_{status}"


# ---------------------------------------------------------------------------
# 9. Blocked and malformed bodies
# ---------------------------------------------------------------------------
def test_safety_finish_reason_raises_blocked():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"finishReason": "SAFETY", "content": {"parts": [{"text": "x"}]}}
                ]
            },
        )

    with pytest.raises(GeminiBlocked) as exc_info:
        call(handler)

    assert exc_info.value.code == "blocked:SAFETY"


def test_empty_candidate_list_raises_bad_response():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"candidates": []})

    with pytest.raises(GeminiBadResponse) as exc_info:
        call(handler)

    assert exc_info.value.code == "no_candidates"


# ---------------------------------------------------------------------------
# 10. Error hygiene: no key, no provider body, in any failure path
# ---------------------------------------------------------------------------
def _non_json_handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        content=f"<html>{PROVIDER_BODY_MARKER}</html>".encode(),
        headers={"Content-Type": "text/html"},
    )


def _blocked_prompt_handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "promptFeedback": {
                "blockReason": "SAFETY",
                "detail": PROVIDER_BODY_MARKER,
            }
        },
    )


def _truncated_handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "finishReason": "MAX_TOKENS",
                    "content": {"parts": [{"text": PROVIDER_BODY_MARKER}]},
                }
            ]
        },
    )


def _timeout_handler(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout(f"timed out {PROVIDER_BODY_MARKER}", request=request)


def _connect_error_handler(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError(f"refused {PROVIDER_BODY_MARKER}", request=request)


@pytest.mark.parametrize(
    "handler",
    [
        status_response(429),
        status_response(401),
        status_response(503),
        _non_json_handler,
        _blocked_prompt_handler,
        _truncated_handler,
        _timeout_handler,
        _connect_error_handler,
    ],
)
def test_exceptions_never_carry_the_api_key_or_the_provider_body(handler: Handler):
    api_key = get_settings().gemini_api_key

    with pytest.raises(Exception) as exc_info:
        call(handler)

    exc = exc_info.value
    rendered = f"{exc!s} {exc!r} {exc.args!r}"

    assert api_key not in rendered
    assert PROVIDER_BODY_MARKER not in rendered
    # Codes stay short and machine-readable, so nothing can hide in them.
    assert exc.args == (exc.code,)
    assert len(exc.code) <= 40
