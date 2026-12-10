"""Shared test setup.

app.main builds Settings at import time, so the environment has to be populated
before any test module imports the app. pytest imports conftest.py before test
modules, which makes this the right place for it.

Values are obviously fake. os.environ takes precedence over the .env file in
pydantic-settings, so a developer's local .env cannot change what these tests
see -- the suite is the same on every machine and in CI.

The second half of this file is the authentication test rig added in P2
component 1: a throwaway signing key, a token factory, and a JWKS endpoint
served over loopback. It lives here rather than in test_auth.py because
components 3 and 4 will need to make authenticated requests too.
"""

import base64
import hashlib
import hmac
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from jwt.algorithms import ECAlgorithm

os.environ["SUPABASE_URL"] = "https://examplerefonly.supabase.co"
os.environ["SUPABASE_PUBLISHABLE_KEY"] = "sb_publishable_fake_for_tests"
os.environ["GEMINI_API_KEY"] = "fake_gemini_key_for_tests"
os.environ["ALLOWED_ORIGINS"] = "http://localhost:8081,https://allowed.example"


# --- signing keys -----------------------------------------------------------
# Generated per test session, never read from disk and never committed. These
# tests therefore need no Supabase project, no network and no real token: the
# suite mints its own ES256 tokens on the same curve (P-256) that the live
# project's JWKS was verified to publish.


class SigningKey:
    """A P-256 key pair plus the public JWK a JWKS endpoint would serve."""

    def __init__(self, kid: str):
        self.kid = kid
        self.private_key = ec.generate_private_key(ec.SECP256R1())

    @property
    def public_jwk(self) -> dict:
        """The public half, shaped the way Supabase publishes it.

        `kid` and `use` are not decoration: PyJWKClient filters a key set down
        to entries whose `use` is "sig" or absent AND that carry a `kid`, so a
        JWK without one would be invisible to the lookup.
        """
        jwk = ECAlgorithm.to_jwk(self.private_key.public_key(), as_dict=True)
        jwk.update({"kid": self.kid, "use": "sig", "alg": "ES256", "key_ops": ["verify"]})
        return jwk


@pytest.fixture(scope="session")
def signing_key() -> SigningKey:
    """The key the project is pretending to sign its tokens with."""
    return SigningKey(kid="test-key-1")


@pytest.fixture(scope="session")
def rotated_signing_key() -> SigningKey:
    """A second key, for the rotation and unknown-`kid` cases."""
    return SigningKey(kid="test-key-2")


# --- the JWKS endpoint ------------------------------------------------------
# A real HTTP server on loopback rather than a monkeypatched fetch_data.
#
# That choice is the whole point of this rig. The behaviour under test is
# PyJWKClient's: a five-minute key-set cache, one forced refetch on an
# unrecognised `kid`, a cooldown that rate-limits those refetches, and a cache
# that survives a failed fetch. Stubbing the fetch method would replace that
# machinery with a re-implementation of it in the test, and the tests would then
# pass whether or not the real client behaved as configured. Serving the
# document over HTTP and counting requests tests the thing that will run in
# production.


class SupabaseStub:
    """A loopback stand-in for the Supabase project, whose answers tests control.

    Serves both of the project's surfaces this backend talks to, because both
    are derived from the one SUPABASE_URL:

    * `/auth/v1/.well-known/jwks.json` -- the key set (P2 component 1)
    * `/rest/v1/...`                   -- PostgREST (P2 component 2)

    For REST it records every request it receives -- method, path, query,
    headers and body -- which is what makes the forwarding and isolation
    assertions possible: they check what actually went over the wire rather
    than what the code intended to send.
    """

    def __init__(self):
        # JWKS state
        self.keys: list[dict] = []
        self.request_count = 0
        self.fail = False
        # PostgREST state
        self.rest_requests: list[dict] = []
        self.rest_status = 200
        self.rest_body: object = []
        self._lock = threading.Lock()
        self._httpd = None
        self._thread = None
        self._base_url = ""

    # --- lifecycle ---
    def start(self) -> None:
        server = self

        class Handler(BaseHTTPRequestHandler):
            # One implementation, four verbs. PostgREST is reached with all of
            # them, and BaseHTTPRequestHandler dispatches on method name.
            def do_GET(self):  # noqa: N802 - name fixed by BaseHTTPRequestHandler
                self._dispatch()

            def do_POST(self):  # noqa: N802
                self._dispatch()

            def do_PATCH(self):  # noqa: N802
                self._dispatch()

            def do_DELETE(self):  # noqa: N802
                self._dispatch()

            def _dispatch(self):
                path, _, query = self.path.partition("?")
                if path.endswith("/.well-known/jwks.json"):
                    self._serve_jwks()
                elif path.startswith("/rest/v1/"):
                    self._serve_rest(path, query)
                else:
                    self.send_error(404)

            # --- JWKS ---
            def _serve_jwks(self):
                with server._lock:
                    server.request_count += 1
                    failing = server.fail
                    body = json.dumps({"keys": list(server.keys)}).encode()

                if failing:
                    # Chosen over a hang: urllib raises HTTPError (a URLError
                    # subclass), which PyJWKClient wraps as
                    # PyJWKClientConnectionError -- the same exception a real
                    # outage produces, without the test waiting for a timeout.
                    self.send_error(500)
                    return

                self._send_json(200, body)

            # --- PostgREST ---
            def _serve_rest(self, path, query):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""

                with server._lock:
                    server.rest_requests.append(
                        {
                            "method": self.command,
                            "path": path,
                            "query": query,
                            # A plain dict of the headers, so assertions can
                            # look for an exact Authorization value.
                            "headers": dict(self.headers.items()),
                            "body": json.loads(raw) if raw else None,
                        }
                    )
                    code = server.rest_status
                    body = json.dumps(server.rest_body).encode() if server.rest_body is not None else b""

                if code == 204 or not body:
                    self.send_response(code)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self._send_json(code, body)

            def _send_json(self, code, body):
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                """Silence the default stderr access log."""

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        # poll_interval is not a detail. shutdown() waits for the serve loop to
        # notice, and the default 0.5s means every test in this file pays half a
        # second in teardown -- 18 seconds across the file, turning a fast suite
        # into one people stop running. 10ms costs nothing on an idle loop.
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self._thread.start()
        host, port = self._httpd.server_address[:2]
        self._base_url = f"http://{host}:{port}"

    def stop(self) -> None:
        """Shut the server down. Idempotent, because the connection-failure
        test stops it mid-test and the fixture teardown stops it again."""
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    # --- what the tests drive ---
    @property
    def base_url(self) -> str:
        """Captured at startup so it survives stop(), which drops the server."""
        return self._base_url

    def serve(self, *keys: SigningKey) -> None:
        with self._lock:
            self.keys = [key.public_jwk for key in keys]

    def reset_count(self) -> None:
        with self._lock:
            self.request_count = 0

    def reset_rest(self) -> None:
        with self._lock:
            self.rest_requests = []

    @property
    def rest_request_count(self) -> int:
        with self._lock:
            return len(self.rest_requests)


@pytest.fixture
def jwks_server(monkeypatch, signing_key):
    """Point the application at a local stand-in for the Supabase project.

    Named for what it did when component 1 introduced it; it now serves the
    REST surface too (see SupabaseStub). The name is kept so component 1's
    tests are untouched by component 2 -- `supabase_stub` below is the same
    object under a clearer name for newer tests.

    SUPABASE_URL is overridden rather than individual URLs patched, because
    Settings derives the issuer, the JWKS URL and the PostgREST base URL from
    that one variable. Moving it moves all three together, which keeps the
    tokens these tests mint consistent with what the dependency validates --
    and incidentally exercises those derivations instead of bypassing them.

    All three lru_caches are cleared on the way in and on the way out:
    Settings because the variable changed, the JWKS client because it holds the
    URL, the cached key set and the cooldown timestamp, and the HTTP client
    because it holds the base URL and a live connection pool. None of them
    should leak into another test.
    """
    from app.auth import get_jwks_client
    from app.config import get_settings
    from app.db import get_http_client

    def clear_caches() -> None:
        get_settings.cache_clear()
        get_jwks_client.cache_clear()
        get_http_client.cache_clear()

    server = SupabaseStub()
    server.start()
    server.serve(signing_key)

    monkeypatch.setenv("SUPABASE_URL", server.base_url)
    clear_caches()
    try:
        yield server
    finally:
        # The shared httpx client is closed before its cache entry is dropped;
        # otherwise the pool would be garbage with sockets still open against a
        # server that is about to stop.
        try:
            get_http_client().close()
        except Exception:  # pragma: no cover - teardown must not mask failures
            pass
        server.stop()
        clear_caches()


@pytest.fixture
def supabase_stub(jwks_server):
    """The same stand-in, under the name component 2's tests read better with."""
    return jwks_server


# --- tokens -----------------------------------------------------------------


def _b64(raw: bytes) -> bytes:
    """base64url without padding, as JWS requires."""
    return base64.urlsafe_b64encode(raw).rstrip(b"=")


def _forge_hs256(payload: dict, headers: dict, key: SigningKey) -> str:
    """Hand-craft the algorithm-confusion token, by hand for a good reason.

    The attack: take the project's PUBLIC key -- published at the JWKS endpoint
    for anyone to fetch -- and use its bytes as an HMAC shared secret, labelling
    the token HS256. A server that reads `alg` from the token's own header
    verifies it with those same public bytes and accepts a token it never
    issued.

    This cannot be built with jwt.encode(): PyJWT refuses to use a PEM key as an
    HMAC secret, raising InvalidKeyError. That refusal is a good thing -- it is
    PyJWT blocking the attack from the signing side -- but it means a faithful
    test has to assemble the token the way an attacker would, with hmac and
    base64, rather than through the library that is trying to prevent it.

    Written out in full rather than skipped: the allow-list in app/auth.py
    exists for exactly this token, so a test that never produces one would
    leave the project's single most important line unverified.
    """
    public_pem = key.private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    header = {"alg": "HS256", "typ": "JWT", **headers}
    signing_input = (
        _b64(json.dumps(header, separators=(",", ":")).encode())
        + b"."
        + _b64(json.dumps(payload, separators=(",", ":")).encode())
    )
    signature = hmac.new(public_pem, signing_input, hashlib.sha256).digest()
    return (signing_input + b"." + _b64(signature)).decode()


@pytest.fixture
def make_token(jwks_server, signing_key):
    """Mint an ES256 token that is valid unless a test asks for otherwise.

    Defaults match a real Supabase access token's shape: the issuer the server
    is pretending to be, `aud` of "authenticated", a UUID subject, and an
    expiry an hour out. Every claim is overridable, and `claims=None` removes
    one, which is how the missing-claim cases are built.
    """

    def _make(
        key: SigningKey | None = None,
        *,
        algorithm: str = "ES256",
        kid: str | None = None,
        **claims,
    ) -> str:
        key = key if key is not None else signing_key
        now = int(time.time())
        payload = {
            "iss": f"{jwks_server.base_url}/auth/v1",
            "aud": "authenticated",
            "sub": str(uuid.uuid4()),
            "role": "authenticated",
            "iat": now,
            "exp": now + 3600,
        }
        payload.update(claims)
        payload = {k: v for k, v in payload.items() if v is not None}

        headers = {"kid": kid if kid is not None else key.kid}

        if algorithm == "HS256":
            return _forge_hs256(payload, headers, key)

        signing_material = None if algorithm == "none" else key.private_key
        return jwt.encode(payload, signing_material, algorithm=algorithm, headers=headers)

    return _make
