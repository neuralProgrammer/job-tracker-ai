"""JWT verification for the Job Tracker API.

The frontend authenticates directly against Supabase Auth and sends the
resulting access token as `Authorization: Bearer <jwt>`. This module turns that
header into a verified user id, or into a 401. Nothing else in the application
is permitted to decide who the caller is.

Why verify here at all, when the same token is forwarded to Supabase and
Postgres checks it too (SPEC.md section 3)? Three reasons, in order of weight:

1. We need a trustworthy `sub` for our own bookkeeping -- the per-user daily
   rate limit in P3 counts rows by user id -- and that happens before any
   database call. Acting on an unverified claim and checking it afterwards is
   the wrong order of operations.
2. A malformed or expired token is rejected without a network round trip, which
   on this deployment means without a Singapore-to-Tokyo hop.
3. Defence in depth. Local verification plus row-level security are two
   independent gates; if either is wrong on its own, tenancy still holds.

This is verification, not decoding. `jwt.decode` without a key and without an
algorithm allow-list reads attacker-controlled JSON; the signature check and the
allow-list below are the whole point.
"""

from functools import lru_cache
from uuid import UUID

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import PyJWKClient
from jwt.exceptions import (
    PyJWKClientConnectionError,
    PyJWKClientError,
    PyJWKSetError,
)

from app.config import Settings, get_settings

# Signing algorithm allow-list. A list of exactly one entry, passed explicitly
# to every decode call.
#
# This is the single most important line in the module. PyJWT will otherwise
# honour the `alg` in the token's own header, which is attacker-controlled: the
# classic algorithm-confusion attack is to re-sign a token as HS256 using the
# project's PUBLIC key as the shared secret, since that key is published at the
# JWKS endpoint for anyone to fetch. An allow-list of ["ES256"] makes that
# token fail before its signature is ever examined. `alg: none` fails the same
# way.
#
# A constant rather than an env var: the project uses asymmetric signing keys,
# which issue ES256 (verified against the live JWKS endpoint), so this is a
# property of the design and not something that varies per deployment.
ALGORITHMS = ["ES256"]

# Required `aud` claim. Supabase documents aud as `string | string[]`, with
# "authenticated" for signed-in users and "anon" for anonymous sign-ins, so this
# is handed to PyJWT's `audience=` parameter (which accepts either shape)
# rather than compared by hand against a string.
#
# Pinning "authenticated" deliberately excludes Supabase anonymous users. That
# is correct here and not an oversight: every row policy in 002_rls.sql is
# scoped `TO authenticated`, so an anonymous token could not read or write a row
# even if this dependency let it through. Rejecting it at the edge means the
# failure is a clean 401 instead of a confusing empty result set.
AUDIENCE = "authenticated"

# --- JWKS client tuning -----------------------------------------------------
# Values chosen against PyJWKClient's actual behaviour in 2.15.1, read rather
# than assumed. See the notes on each one.

# How long a fetched key set is served from memory before it is refetched. At
# 300s the steady state is one outbound request per five minutes, whatever the
# request rate.
#
# Honest limit, and a correction to an earlier draft of SPEC.md section 5: a
# failed fetch does NOT wipe a cached key set (PyJWKClient only writes the cache
# on success), so a brief Supabase blip is invisible to callers holding tokens
# signed by a key we already hold. But once this lifespan expires the cache
# reports itself empty, so an outage lasting longer than it does produce 503s.
# Accepted rather than engineered away: the alternative is holding a
# last-known-good key set indefinitely, which means verifying against keys we
# can no longer confirm have not been revoked.
JWKS_CACHE_LIFESPAN_SECONDS = 300

# Minimum gap between forced refetches triggered by an unrecognised `kid`.
#
# This is the mitigation for the fetch-amplification weakness in SPEC.md
# section 5. Without it, an unauthenticated caller sending a stream of tokens
# bearing random `kid` values drives one outbound JWKS request per request,
# turning our 401 path into an amplifier pointed at Supabase. With it, that
# stream costs at most one fetch per 30 seconds and the rest fail from cache.
#
# The cost is bounded and acceptable: a key rotated seconds ago may take up to
# this long to become usable, during which tokens signed by it get a 401. The
# previous key stays published, so existing sessions are unaffected.
JWKS_REFETCH_COOLDOWN_SECONDS = 30

# HTTP timeout for a JWKS fetch. PyJWKClient's default is 30 seconds, which is
# far too long here: the fetch runs in a threadpool worker, so a hung endpoint
# would hold a worker for half a minute per request on a free-tier instance with
# few of them. Five seconds is generous for a CDN-served static document, and
# failing fast turns a hang into an honest 503.
JWKS_HTTP_TIMEOUT_SECONDS = 5


# Extracts and shape-checks the Authorization header. auto_error=True is
# deliberate and was verified against the pinned FastAPI (0.166.0) rather than
# assumed: a missing header and a non-Bearer scheme both produce 401 with
# `WWW-Authenticate: Bearer`. Older FastAPI returned 403 here, which the spec
# does not want, so tests/test_auth.py pins the status code -- if a future
# version regresses, the suite fails instead of the API quietly changing.
bearer_scheme = HTTPBearer(
    description="Supabase access token obtained by the client from Supabase Auth.",
)


def _unauthorized(detail: str) -> HTTPException:
    """Build a 401 carrying the challenge header RFC 6750 asks for.

    Details are coarse on purpose. The caller learns that the token was
    unacceptable, and -- in the one case where it changes what they should do --
    that it was expired. It never learns which check failed, so the endpoint
    cannot be used as an oracle for whether a `kid` exists, whether a signature
    was close, or which claim was wrong. The token is never echoed back.
    """
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def _service_unavailable() -> HTTPException:
    """503 for a failure that is ours or Supabase's, never the caller's.

    Distinct from 401 because the two mean opposite things to a client: a 401
    says stop and re-authenticate, a 503 says the credential may well be fine
    and retrying later is reasonable. Collapsing them would send users to a
    login screen during someone else's outage.

    Never 500. An unhandled exception on this path would read as a bug in our
    verification logic and risks a stack trace in the response.
    """
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Authentication service unavailable",
    )


@lru_cache
def get_jwks_client() -> PyJWKClient:
    """Return the process-wide JWKS client, building it on first use.

    Lazy, for two reasons that are easy to overlook:

    * Importing this module must not touch the network. app.main builds
      Settings at import time and `/health` must stay liveness-only; a client
      constructed at import that fetched eagerly would make a cold start depend
      on Supabase being reachable, and a Supabase blip during a deploy would
      fail the deploy.
    * PyJWKClient's constructor does not fetch -- the first fetch happens on
      first use -- but building it here keeps the single-instance guarantee
      explicit rather than incidental.

    One instance matters: the key cache and the refetch cooldown live on the
    object, so a client built per request would cache nothing and cool nothing
    down, which would reintroduce exactly the amplification this is guarding
    against. @lru_cache is the same pattern get_settings() uses, and gives tests
    a cache_clear() seam.

    PyJWKClient guards its own lookups with an RLock, so sharing one instance
    across threadpool workers is safe.
    """
    settings = get_settings()
    return PyJWKClient(
        settings.jwks_url,
        # Tier 1: cache the whole key set. On by default; stated so the TTL
        # below is clearly deliberate.
        cache_jwk_set=True,
        lifespan=JWKS_CACHE_LIFESPAN_SECONDS,
        # Tier 2: the per-`kid` LRU cache, left OFF (its default). It has no
        # time-based expiry at all, so a key that Supabase revokes could keep
        # verifying tokens until it happened to be evicted by size pressure.
        # Tier 1 already removes the per-request network cost, so this buys
        # nothing but a way to honour a dead key.
        cache_keys=False,
        cooldown_duration=JWKS_REFETCH_COOLDOWN_SECONDS,
        timeout=JWKS_HTTP_TIMEOUT_SECONDS,
    )


def get_current_user_id(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> UUID:
    """Verify the bearer token and return the authenticated user's id.

    Declared `def` rather than `async def` on purpose. PyJWKClient fetches over
    urllib, which blocks; in an async dependency that would stall the event loop
    for every concurrent request for as long as the fetch took. FastAPI runs a
    sync dependency in a threadpool, so the block is confined to one worker. The
    threadpool hop costs microseconds and only the signature check -- not the
    network -- happens on the common path anyway.

    Returns a UUID rather than a string so a malformed identity cannot travel
    any further than this function.

    Note what is NOT trusted from the token: the `role` claim is read by nothing
    here. Our side keys off `sub` alone, and Postgres derives the role it applies
    from the forwarded JWT itself.
    """
    token = credentials.credentials

    # Step 1: find the public key this token claims to be signed with.
    #
    # This reads the UNVERIFIED header to get its `kid`, which is safe because
    # the only thing done with that value is a lookup in a key set we fetched
    # ourselves. A `kid` we do not hold ends as a 401; it never selects a key
    # from anywhere but the project's own JWKS.
    try:
        signing_key = get_jwks_client().get_signing_key_from_jwt(token)
    except PyJWKClientConnectionError:
        # The JWKS endpoint was unreachable, timed out, or redirected (PyJWT
        # refuses to follow redirects here). Caught BEFORE PyJWKClientError
        # because it is a subclass of it -- reversing these two would report
        # every Supabase outage as a bad token.
        raise _service_unavailable() from None
    except PyJWKSetError:
        # The endpoint answered, but with a key set containing nothing usable.
        # Their problem or ours, not the caller's, so 503 rather than 401.
        raise _service_unavailable() from None
    except PyJWKClientError:
        # Overwhelmingly: an unknown `kid` that survived one forced refetch,
        # i.e. a token this project did not sign. A clean 401, as SPEC.md
        # section 5 specifies.
        #
        # Known imprecision, recorded rather than hidden: the rarer
        # "endpoint returned no signing keys" case lands here too and would be
        # better as a 503. Separating them would mean matching on exception
        # message text, which is a worse dependency than this inaccuracy. A 401
        # is the safe direction to be wrong in -- it leaks nothing.
        raise _unauthorized("Invalid token") from None
    except jwt.PyJWTError:
        # The token is not a well-formed JWT, so its header could not be read.
        raise _unauthorized("Invalid token") from None

    # Step 2: verify the signature and every claim we rely on.
    #
    # The `require` option exists for `exp`, and that is not a formality --
    # tested rather than assumed. PyJWT raises MissingRequiredClaimError for an
    # absent `iss` or `aud` on its own, because an expected value was supplied
    # for each and it has something to compare against. `exp` has no expected
    # value, so PyJWT's expiry check simply does not run when the claim is
    # missing: WITHOUT `require`, a token bearing no `exp` at all verifies, and
    # keeps verifying forever. Listing `sub` too is belt-and-braces, since the
    # UUID parse below would reject its absence anyway.
    try:
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=ALGORITHMS,
            audience=AUDIENCE,
            issuer=settings.jwt_issuer,
            options={"require": ["exp", "iss", "aud", "sub"]},
        )
    except jwt.ExpiredSignatureError:
        # The one distinction worth exposing: a client that knows its token
        # expired refreshes it, where a client told only "invalid" logs the user
        # out. Expiry is not a secret -- it is a claim in a token the client
        # already holds -- so saying so leaks nothing.
        raise _unauthorized("Token expired") from None
    except jwt.PyJWTError:
        # Everything else collapses to one answer: bad signature, disallowed
        # algorithm, wrong issuer, wrong audience, missing required claim,
        # malformed payload.
        raise _unauthorized("Invalid token") from None

    # Step 3: the subject must be a UUID, because that is what user_id is in
    # every table. A token signed by the right key with a junk `sub` is still a
    # token we cannot act on.
    try:
        return UUID(claims["sub"])
    except (KeyError, TypeError, ValueError):
        raise _unauthorized("Invalid token") from None
