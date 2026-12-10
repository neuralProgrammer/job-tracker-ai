"""Tests for GET /health.

Covers the seven locally checkable acceptance criteria for component 4. The
eighth -- a Render cold start answering within the 30 to 50 second wake window
-- needs a deployment and is verified at the story-5 deploy.
"""

import ipaddress
import json
import os
import pathlib
import socket
import subprocess
import sys
import time

import pytest
from fastapi.testclient import TestClient

from app.main import APP_VERSION, SERVICE_NAME, app

client = TestClient(app)

EXPECTED_BODY = {"status": "ok", "service": SERVICE_NAME, "version": APP_VERSION}


# --- 1. unauthenticated request succeeds, body is exactly the schema ---------

def test_health_without_authorization_returns_exact_body():
    response = client.get("/health")
    assert response.status_code == 200
    # Equality on the whole dict, not a subset check: this fails if a field is
    # ever added, which is the point. An unauthenticated public endpoint should
    # not grow fields without someone deciding to.
    assert response.json() == EXPECTED_BODY


# --- 2. an Authorization header is ignored, not rejected ---------------------

def test_health_with_authorization_header_still_returns_200():
    """/health must not acquire an auth requirement.

    This passes today because nothing applies a dependency to it. It is here to
    fail in P2 if authentication is ever attached to the application or added as
    middleware instead of living on the /api routers.
    """
    response = client.get(
        "/health",
        headers={"Authorization": "Bearer not.a.real.token"},
    )
    assert response.status_code == 200
    assert response.json() == EXPECTED_BODY


def test_health_route_has_no_dependencies():
    """Structural guard behind criterion 2.

    Inspects the resolved dependency tree for the route rather than its
    behaviour, so a global dependency added to FastAPI(dependencies=[...]) is
    caught even if it happens to let the request through.
    """
    routes = [r for r in app.routes if getattr(r, "path", None) == "/health"]
    assert len(routes) == 1, "expected exactly one /health route"
    assert routes[0].dependant.dependencies == []


# --- 3. OpenAPI documents the endpoint and its schema -----------------------

def test_health_is_documented_in_openapi():
    schema = client.get("/openapi.json").json()
    assert "/health" in schema["paths"]
    assert "get" in schema["paths"]["/health"]

    ref = schema["paths"]["/health"]["get"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"]["$ref"]
    model_name = ref.rsplit("/", 1)[-1]
    properties = schema["components"]["schemas"][model_name]["properties"]
    assert set(properties) == {"status", "service", "version"}

    # The declared version is the constant, so /docs and /health agree.
    assert schema["info"]["version"] == APP_VERSION


def test_docs_page_is_served():
    assert client.get("/docs").status_code == 200


# --- 4. HEAD behaviour, verified rather than assumed ------------------------

def test_head_health_returns_405():
    """Verified behaviour, not assumed: HEAD is NOT allowed.

    The plan for this component guessed that Starlette adds HEAD to routes
    declaring GET. It does not -- this returns 405 with an `allow: GET` header.

    Pinned as 405 rather than "fixed" to 200, because nothing in the design
    needs HEAD: the frontend probe uses GET, Render's health check uses GET, and
    spec section 3 explicitly rejects a self-pinging timer, so there is no
    uptime monitor to accommodate. Supporting HEAD would be one decorator
    change (api_route with methods=["GET", "HEAD"]); this test is here so that
    choice is deliberate and visible rather than discovered by a confused
    external monitor.
    """
    response = client.head("/health")
    assert response.status_code == 405
    assert "GET" in response.headers.get("allow", "")


# --- 5. CORS: allowed and disallowed origins -------------------------------

def test_simple_get_from_allowed_origin_exposes_the_response():
    """A simple GET needs no preflight, but the browser will not let JavaScript
    read the response without this header, and the frontend calls /health
    cross-origin."""
    response = client.get("/health", headers={"Origin": "http://localhost:8081"})
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:8081"


def test_simple_get_from_disallowed_origin_omits_the_header():
    """The request itself still succeeds -- CORS is enforced in the browser, not
    by refusing the request. What matters is that the header is absent, so the
    calling page cannot read the body."""
    response = client.get("/health", headers={"Origin": "https://evil.example"})
    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


def test_preflight_from_disallowed_origin_is_rejected():
    response = client.options(
        "/health",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


# --- 6. no external calls, no heavy imports --------------------------------

def _is_loopback_address(address) -> bool:
    """True for addresses that never leave the machine.

    A non-tuple address is an AF_UNIX path or similar and is local by
    definition. For host/port tuples, an empty host is a wildcard bind and
    "localhost" and any loopback IP are local.
    """
    if not isinstance(address, tuple) or not address:
        return True
    host = address[0]
    if host in (None, "", "localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        # A hostname that is not an IP literal. getaddrinfo is guarded
        # separately, so reaching here with one means something bypassed DNS.
        return False


def test_health_makes_no_network_call(monkeypatch):
    """Prove /health reaches no other host, on Windows and on Linux.

    Guarding socket CREATION does not work cross-platform. On Linux asyncio's
    self-pipe is an AF_UNIX socketpair, but on Windows the ProactorEventLoop
    uses socket.socketpair(), whose CPython fallback is implemented by binding a
    listener on 127.0.0.1 and connecting to it over AF_INET. A blanket
    AF_INET/AF_INET6 creation guard therefore kills the event loop before the
    ASGI request is dispatched.

    So this guards the DESTINATION instead, which is what actually distinguishes
    the event loop's plumbing from an outbound API call:

    * socket.getaddrinfo raises for any host that is not loopback. Reaching
      Supabase or Gemini by hostname requires it.
    * connect and connect_ex raise for any address that is not loopback.
      Reaching them by IP requires it.

    Both the Linux AF_UNIX socketpair (which never calls connect) and the
    Windows loopback socketpair (which connects to 127.0.0.1) pass through
    untouched, while any attempt to leave the machine fails the test. This is a
    behavioural check, not a source inspection -- the handler runs for real.

    Known limit, stated rather than hidden: a call to a service on localhost
    would not be caught. Nothing in this project has one.
    """
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def guarded_connect(self, address):
        if not _is_loopback_address(address):
            raise AssertionError(f"/health connected to a remote address: {address!r}")
        return real_connect(self, address)

    def guarded_connect_ex(self, address):
        if not _is_loopback_address(address):
            raise AssertionError(f"/health connected to a remote address: {address!r}")
        return real_connect_ex(self, address)

    def guarded_getaddrinfo(host, *args, **kwargs):
        if not _is_loopback_address((host, None)):
            raise AssertionError(f"/health resolved a remote hostname: {host!r}")
        return real_getaddrinfo(host, *args, **kwargs)

    real_getaddrinfo = socket.getaddrinfo

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)

    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == EXPECTED_BODY


def test_network_guard_blocks_remote_but_allows_loopback(monkeypatch):
    """The guard above is only worth having if it still catches a real call.

    Asserts both halves: the exact loopback sequence Windows socketpair uses is
    permitted, and a remote hostname or IP is refused. Without this, a guard
    that silently allowed everything would leave the test above passing for the
    wrong reason.
    """
    assert _is_loopback_address(("127.0.0.1", 0)) is True
    assert _is_loopback_address(("::1", 0)) is True
    assert _is_loopback_address(("localhost", 0)) is True
    assert _is_loopback_address(("/tmp/some.sock")) is True
    assert _is_loopback_address(("examplerefonly.supabase.co", 443)) is False
    assert _is_loopback_address(("93.184.216.34", 80)) is False

    # The Windows socketpair fallback, reproduced: bind a listener on loopback
    # and connect to it. This must keep working under the guard.
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        client_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            client_sock.connect(listener.getsockname())
        finally:
            client_sock.close()
    finally:
        listener.close()


@pytest.fixture(scope="module")
def modules_imported_by_app() -> set[str]:
    """Everything in sys.modules after importing app.main, and nothing else.

    Runs in a subprocess, which is the point. The original version of this
    guard inspected THIS process's sys.modules, and that only worked while no
    test imported a client library: pytest runs the whole suite in one
    interpreter, so tests/test_auth.py importing PyJWT -- several modules
    before this file, alphabetically -- was enough to defeat it. The assertion
    would have had to be deleted to keep the suite green, which is the worst
    outcome for a guard.

    A clean interpreter measures what the guard was always about: what
    importing the application COSTS, independent of what the test suite
    happens to touch. That is stricter than before, not weaker.

    The environment is passed explicitly rather than inherited so the result
    cannot depend on which tests ran first, or on a developer's .env.
    """
    backend_dir = pathlib.Path(__file__).resolve().parent.parent
    probe = "import app.main, json, sys; print(json.dumps(sorted(sys.modules)))"
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=backend_dir,
        env={
            **os.environ,
            "SUPABASE_URL": "https://examplerefonly.supabase.co",
            "SUPABASE_PUBLISHABLE_KEY": "sb_publishable_fake_for_tests",
            "GEMINI_API_KEY": "fake_gemini_key_for_tests",
            "ALLOWED_ORIGINS": "http://localhost:8081",
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return set(json.loads(result.stdout))


@pytest.mark.parametrize("module", ["supabase", "google", "gotrue", "postgrest", "realtime"])
def test_no_dependency_clients_are_imported(module, modules_imported_by_app):
    """Importing the app must not pull in a Supabase or Gemini client.

    `google` covers the Gemini client, which belongs to P3 and has no business
    being imported before then. The Supabase entries are the realistic P2
    regression: `supabase` reaches gotrue, postgrest, realtime, storage3 and
    supafunc, and importing that tree at module scope would put all of it in
    every cold start, on a free tier where cold start is user-visible.

    `jwt` is deliberately NOT in this list, and this is the one thing the guard
    gave up when it moved into a subprocess. PyJWT is now part of this
    application: app/auth.py imports it, and from component 3 the routers
    import app/auth.py, so `jwt` will legitimately appear here. Asserting its
    absence would mean asserting that authentication is not wired up.
    """
    assert module not in modules_imported_by_app


def test_app_import_builds_no_jwks_client():
    """The companion to the above, for the dependency we DO import.

    PyJWT being imported is fine; PyJWT reaching the network at import time is
    not. app/auth.py builds its JWKS client lazily behind an lru_cache, so a
    clean interpreter that has imported the application must have built zero of
    them. If it had built one, a cold start would depend on Supabase being
    reachable at that moment and a blip during a deploy would fail the deploy.

    Asserted against the cache itself rather than by watching for a socket,
    because that is the actual invariant and it stays true once component 3
    wires the dependency into the routers. The import of app.auth below is the
    test's own -- it is what makes the counter readable -- and happens after
    app.main, so it cannot be what populated the cache.
    """
    backend_dir = pathlib.Path(__file__).resolve().parent.parent
    probe = (
        "import app.main;"
        " import app.auth;"
        " print(app.auth.get_jwks_client.cache_info().currsize)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=backend_dir,
        env={
            **os.environ,
            "SUPABASE_URL": "https://examplerefonly.supabase.co",
            "SUPABASE_PUBLISHABLE_KEY": "sb_publishable_fake_for_tests",
            "GEMINI_API_KEY": "fake_gemini_key_for_tests",
            "ALLOWED_ORIGINS": "http://localhost:8081",
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert result.stdout.strip() == "0"


# --- 7. response time sanity check ----------------------------------------

def test_health_responds_quickly():
    """Loose bound, deliberately. This catches a dependency call creeping in,
    not microsecond regressions, so it is set well above normal noise to avoid
    a flaky test."""
    client.get("/health")  # warm up: first call pays import and setup costs

    durations = []
    for _ in range(20):
        start = time.perf_counter()
        client.get("/health")
        durations.append((time.perf_counter() - start) * 1000)

    durations.sort()
    median_ms = durations[len(durations) // 2]
    print(f"\n/health median over 20 calls: {median_ms:.2f} ms")
    assert median_ms < 50
