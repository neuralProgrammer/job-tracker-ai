"""Tests for the JWT verification dependency (P2 component 1).

Scope, stated plainly so nothing here is mistaken for more than it is: these
are APPLICATION-level tests. They prove that this backend accepts a correctly
signed, correctly claimed token and rejects everything else, using tokens the
suite mints itself against a throwaway P-256 key and a JWKS endpoint served
over loopback.

They prove NOTHING about row-level security. No row is read or written, no
Supabase project is contacted, and no policy is evaluated. Tenancy isolation is
enforced by Postgres and is verified separately by the opt-in integration test
in component 5 and by the two-user behavioural test recorded in SPEC.md
section 2. A green run of this file means "our gate works", not "user B cannot
read user A's rows".

The rig (key pair, token factory, JWKS server) lives in conftest.py.
"""

import time
from uuid import UUID, uuid4

import jwt
import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.auth import (
    ALGORITHMS,
    AUDIENCE,
    JWKS_CACHE_LIFESPAN_SECONDS,
    JWKS_HTTP_TIMEOUT_SECONDS,
    JWKS_REFETCH_COOLDOWN_SECONDS,
    get_current_user_id,
    get_jwks_client,
)

# A minimal application exercising the dependency in isolation.
#
# Built here rather than by importing app.main, because wiring authentication
# into the real application is component 3's job. Testing the dependency through
# its own route keeps this file honest about what it covers and means these
# tests do not have to be rewritten when the real routers arrive.
probe_app = FastAPI()


@probe_app.get("/protected")
def protected(user_id: UUID = Depends(get_current_user_id)) -> dict:
    return {"user_id": str(user_id)}


client = TestClient(probe_app, raise_server_exceptions=False)


def _get(token: str | None = None, scheme: str = "Bearer"):
    headers = {"Authorization": f"{scheme} {token}"} if token is not None else {}
    return client.get("/protected", headers=headers)


# --- 1. the happy path ------------------------------------------------------


def test_valid_token_is_accepted_and_subject_is_returned(jwks_server, make_token):
    """A properly signed token with the right claims authenticates.

    The assertion is on the returned subject, not merely on the status code:
    a dependency that returned the wrong user would be a tenancy bug, not a
    cosmetic one.
    """
    subject = str(uuid4())
    response = _get(make_token(sub=subject))
    assert response.status_code == 200
    assert response.json() == {"user_id": subject}


def test_aud_may_be_a_list_containing_authenticated(jwks_server, make_token):
    """Supabase documents `aud` as `string | string[]`.

    Here because it is the reason the audience check is delegated to PyJWT's
    `audience=` parameter instead of being compared by hand: a hand-rolled
    `claims["aud"] == "authenticated"` would reject this valid token.
    """
    response = _get(make_token(aud=["authenticated", "some-other-audience"]))
    assert response.status_code == 200


# --- 2. a missing or malformed header --------------------------------------


def test_missing_authorization_header_returns_401(jwks_server):
    """No credentials at all.

    Pins FastAPI's own behaviour, which is version-dependent: older releases
    answered 403 here. The spec requires 401, so if a dependency bump changes
    this back, the suite fails rather than the API quietly changing.
    """
    response = _get()
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_non_bearer_scheme_returns_401(jwks_server, make_token):
    """A valid token presented under the wrong scheme is still unauthenticated."""
    response = _get(make_token(), scheme="Basic")
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize(
    "garbage",
    [
        "not-a-jwt",
        "two.segments",
        "aaa.bbb.ccc",
        "." * 10,
        "eyJhbGciOiJFUzI1NiJ9.not-valid-base64url.signature",
    ],
)
def test_malformed_token_returns_401(jwks_server, garbage):
    """Nothing that is not a well-formed JWT may reach the decode step."""
    response = _get(garbage)
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid token"


def test_empty_bearer_value_is_rejected_before_our_code_runs(jwks_server):
    """`Authorization: Bearer ` with nothing after it.

    Separated from the cases above because it fails one layer earlier, and the
    difference is worth recording rather than papering over: HTTPBearer treats
    an empty credential as no credential, so the detail is FastAPI's "Not
    authenticated" and get_current_user_id is never entered. Still a 401 with
    the right challenge header, which is all a client can observe.
    """
    response = _get("")
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json()["detail"] == "Not authenticated"


# --- 3. expiry --------------------------------------------------------------


def test_expired_token_returns_401_and_says_so(jwks_server, make_token):
    """Expiry is the one failure reported distinguishably.

    A client that knows the token expired refreshes it; a client told only
    "invalid" logs the user out. Nothing leaks: `exp` is a claim in a token the
    caller already holds.
    """
    now = int(time.time())
    response = _get(make_token(iat=now - 7200, exp=now - 3600))
    assert response.status_code == 401
    assert response.json()["detail"] == "Token expired"


def test_token_expiring_one_second_ago_is_rejected(jwks_server, make_token):
    """No accidental leeway. PyJWT's default is zero and this pins it."""
    response = _get(make_token(exp=int(time.time()) - 1))
    assert response.status_code == 401
    assert response.json()["detail"] == "Token expired"


# --- 4. claim validation ----------------------------------------------------


def test_wrong_issuer_returns_401(jwks_server, make_token):
    """A token signed by our key but issued by something else.

    Guards the derivation in Settings.jwt_issuer as much as the decode call.
    """
    response = _get(make_token(iss="https://attacker.example/auth/v1"))
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid token"


def test_wrong_audience_returns_401(jwks_server, make_token):
    response = _get(make_token(aud="some-other-service"))
    assert response.status_code == 401


def test_anon_audience_is_rejected(jwks_server, make_token):
    """Supabase anonymous sign-ins carry `aud: "anon"`.

    Rejected deliberately, not incidentally: every policy in 002_rls.sql is
    scoped TO authenticated, so an anonymous token could not touch a row
    anyway. Failing at the edge turns a confusing empty result into a 401.
    """
    response = _get(make_token(aud="anon"))
    assert response.status_code == 401


@pytest.mark.parametrize("claim", ["exp", "iss", "aud", "sub"])
def test_token_missing_a_required_claim_returns_401(jwks_server, make_token, claim):
    """A token that OMITS a claim must not pass the check meant to catch it.

    The `exp` case is the one that matters, and it was measured rather than
    assumed: removing the `require` option leaves an absent `iss` or `aud`
    still caught by PyJWT (an expected value was supplied for each, so it has
    something to compare against), but an absent `exp` ACCEPTED -- PyJWT's
    expiry check has nothing to run against and silently does not. A token with
    no `exp` would then verify forever, which is the strongest token a
    forger could ask for short of signing one.
    """
    response = _get(make_token(**{claim: None}))
    assert response.status_code == 401


@pytest.mark.parametrize("subject", ["not-a-uuid", "", "12345", "../../etc/passwd"])
def test_non_uuid_subject_returns_401(jwks_server, make_token, subject):
    """A correctly signed token with a junk subject is still unusable.

    user_id is a uuid column in all three tables, so a subject that is not one
    can never be acted on. Rejecting it here means no other layer has to.
    """
    response = _get(make_token(sub=subject))
    assert response.status_code == 401


# --- 5. signature and algorithm attacks ------------------------------------


def test_token_signed_by_an_unpublished_key_returns_401(
    jwks_server, make_token, rotated_signing_key, signing_key
):
    """Right `kid`, wrong key: a forged signature.

    The token advertises the published key's `kid` but is signed with a
    different private key, so the lookup succeeds and the signature check is
    what must fail.
    """
    response = _get(make_token(rotated_signing_key, kid=signing_key.kid))
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid token"


def test_algorithm_confusion_hs256_with_public_key_returns_401(
    jwks_server, make_token, signing_key
):
    """The attack the algorithm allow-list exists to stop.

    The token is signed HS256 using the project's PUBLIC key as the shared
    secret -- a key anyone can fetch from the JWKS endpoint. A server that
    trusted the header's `alg` would verify it with those same bytes and accept
    a token it never issued. `algorithms=["ES256"]` rejects it on the algorithm
    before the key is even prepared (verified: PyJWT raises
    InvalidAlgorithmError, not a key error).

    The forged HMAC is genuinely valid for that public key -- this is a real
    forgery, not a corrupt token.
    """
    forged = make_token(algorithm="HS256")

    # Guards against this test quietly degrading into a duplicate of the
    # malformed-token cases. The forgery has to REACH the decode step to prove
    # anything: a well-formed HS256 header carrying a `kid` the JWKS endpoint
    # publishes, so the key lookup succeeds and the allow-list is what rejects.
    header = jwt.get_unverified_header(forged)
    assert header["alg"] == "HS256"
    assert header["kid"] == signing_key.kid

    response = _get(forged)
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid token"


def test_unsigned_alg_none_token_returns_401(jwks_server, make_token):
    """`alg: none` with an empty signature, rejected by the same allow-list."""
    response = _get(make_token(algorithm="none"))
    assert response.status_code == 401


def test_unknown_kid_returns_401(jwks_server, make_token, rotated_signing_key):
    """A `kid` this project never published, after the one permitted refetch."""
    response = _get(make_token(rotated_signing_key))
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid token"


def test_token_without_a_kid_header_returns_401(jwks_server, make_token):
    response = _get(make_token(kid=""))
    assert response.status_code == 401


def test_no_failure_response_echoes_the_token(jwks_server, make_token):
    """A rejected credential must not come back in the response.

    Cheap to assert, and the kind of leak that is easy to introduce later by
    adding the token to an error message while debugging.
    """
    token = make_token(iss="https://attacker.example/auth/v1")
    response = _get(token)
    assert response.status_code == 401
    assert token not in response.text
    # Not even the signature segment, which is the part worth stealing.
    assert token.rsplit(".", 1)[-1] not in response.text


# --- 6. JWKS fetching: caching, cooldown, rotation, outage -----------------
# These drive the real PyJWKClient against the loopback endpoint and count
# requests, so they test the client as configured rather than a stub of it.


def test_jwks_client_is_configured_as_designed(jwks_server):
    """The tuning is part of the design, so it is asserted, not just commented.

    Covers the three values whose behaviour is impractical to prove directly in
    a fast test -- notably the timeout, which could only be observed by making
    the suite wait for it.
    """
    jwks_client = get_jwks_client()
    assert jwks_client.timeout == JWKS_HTTP_TIMEOUT_SECONDS == 5
    assert jwks_client.cooldown_duration == JWKS_REFETCH_COOLDOWN_SECONDS == 30
    assert jwks_client.jwk_set_cache is not None
    assert jwks_client.jwk_set_cache.lifespan == JWKS_CACHE_LIFESPAN_SECONDS == 300
    # The per-key LRU is off: it has no TTL, so it could outlive a revocation.
    assert jwks_client.uri == f"{jwks_server.base_url}/auth/v1/.well-known/jwks.json"
    assert ALGORITHMS == ["ES256"]
    assert AUDIENCE == "authenticated"


def test_jwks_is_not_fetched_until_a_token_arrives(jwks_server):
    """Laziness, observably.

    Building the client must not touch the network: a fetch at construction
    would make a cold start -- and therefore a Render deploy -- depend on
    Supabase being reachable at that moment.
    """
    get_jwks_client()
    assert jwks_server.request_count == 0


def test_key_set_is_cached_across_requests(jwks_server, make_token):
    """Many verifications, one fetch.

    Without this the API would make an outbound request per authenticated
    request, across the Singapore-to-Tokyo hop, on every endpoint.
    """
    for _ in range(5):
        assert _get(make_token()).status_code == 200
    assert jwks_server.request_count == 1


def test_unknown_kid_during_cooldown_does_not_refetch(
    jwks_server, make_token, rotated_signing_key
):
    """The fetch-amplification mitigation, measured.

    An unauthenticated caller sending a stream of tokens with random `kid`
    values must not drive one outbound JWKS request each. The first request
    populates the cache; the unknown-`kid` requests that follow are inside the
    cooldown window and must cost nothing.
    """
    assert _get(make_token()).status_code == 200
    jwks_server.reset_count()

    for _ in range(10):
        assert _get(make_token(rotated_signing_key)).status_code == 401

    assert jwks_server.request_count == 0


def test_rotated_key_is_picked_up_after_the_cooldown(
    jwks_server, make_token, signing_key, rotated_signing_key
):
    """Key rotation resolves itself without a restart.

    The cooldown is rewound rather than waited out -- sleeping 30 seconds in a
    unit test is not worth the fidelity. This is the documented cost of the
    mitigation above: a key rotated seconds ago can take up to the cooldown
    period to become usable, while the previous key keeps working throughout.
    """
    assert _get(make_token()).status_code == 200

    # Supabase rotates: both keys are published, the old one still present so
    # existing sessions keep verifying.
    jwks_server.serve(signing_key, rotated_signing_key)
    jwks_server.reset_count()

    jwks_client = get_jwks_client()
    jwks_client._last_successful_fetch -= JWKS_REFETCH_COOLDOWN_SECONDS + 1

    assert _get(make_token(rotated_signing_key)).status_code == 200
    assert jwks_server.request_count == 1
    # The previously published key is unaffected.
    assert _get(make_token(signing_key)).status_code == 200


def test_unreachable_jwks_endpoint_returns_503_not_401(jwks_server, make_token):
    """An outage is not a bad credential.

    503 keeps the two meanings apart: a 401 here would send every user to a
    login screen during someone else's incident. And never a 500 -- this path
    is handled, not accidental.
    """
    jwks_server.fail = True
    response = _get(make_token())
    assert response.status_code == 503
    assert response.json()["detail"] == "Authentication service unavailable"


def test_cached_keys_survive_a_failed_refetch(
    jwks_server, make_token, rotated_signing_key
):
    """A failed fetch must not empty a good cache.

    PyJWKClient writes its cache only on success, which is what stops a
    transient blip from invalidating every session. Asserted because the
    opposite -- clearing the cache in a `finally` -- is the obvious way to write
    that code and would turn a five-second outage into a mass logout.

    The honest limit, recorded in app/auth.py: this holds only while the cached
    key set is inside its lifespan. An outage lasting longer than the TTL does
    produce 503s.
    """
    assert _get(make_token()).status_code == 200

    jwks_server.fail = True
    jwks_client = get_jwks_client()
    jwks_client._last_successful_fetch -= JWKS_REFETCH_COOLDOWN_SECONDS + 1

    # Forces a refetch, which fails.
    assert _get(make_token(rotated_signing_key)).status_code == 503

    # The key set fetched before the outage is still there.
    jwks_server.fail = False
    jwks_server.reset_count()
    assert _get(make_token()).status_code == 200
    assert jwks_server.request_count == 0


# --- 7. the dependency is not wired into the real app yet ------------------


def test_authenticated_routes_exist_and_are_protected(jwks_server):
    """The component 1 tripwire, rewritten in component 3 as planned.

    It used to assert that NO /api route existed -- a guard against CRUD being
    smuggled in ahead of its review. Component 3 is that review, so the
    assertion is inverted rather than deleted: the authenticated surface now
    exists, it is protected, and /health is still not.

    Asserted through the OpenAPI schema and real requests rather than by
    walking app.routes, because this FastAPI version holds an included router
    as a single lazy object rather than flattening its routes onto the
    application -- so a structural walk would report no /api paths even though
    they serve. Behaviour is the invariant worth pinning anyway.
    """
    from app.main import app as real_app

    with TestClient(real_app) as real_client:
        paths = real_client.get("/openapi.json").json()["paths"]
        assert "/api/applications" in paths, "the authenticated surface should exist"
        assert "/health" in paths

        # Protected: no token means no entry, on every method the router serves.
        assert real_client.get("/api/applications").status_code == 401
        assert real_client.post("/api/applications", json={}).status_code == 401

        # And /health is still public, which registering a router must not change.
        assert real_client.get("/health").status_code == 200

    health = [r for r in real_app.routes if getattr(r, "path", None) == "/health"]
    assert len(health) == 1
    assert health[0].dependant.dependencies == []
