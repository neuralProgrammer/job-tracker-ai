"""Request-scoped Supabase data access over PostgREST.

Shape of this module, and the one idea it is built on: there is exactly ONE
shared HTTP client for the whole process, and it never learns who the caller
is. The caller's token travels as a per-request header and lives nowhere else.

That inversion is deliberate. The obvious alternative -- a client object that
holds the caller's credentials -- is what the Supabase Python SDK offers, and
its `auth(token)` assigns `self.headers["Authorization"]`, mutating the client.
With one shared client that is a cross-tenant race: two concurrent requests, and
A can set its token only for B to overwrite it before A's query is sent, so A's
query runs as B. The SDK's safe usage is a client per request, which on a free
tier means a new connection pool and a fresh TLS handshake for every call,
across the Singapore-to-Tokyo hop this deployment has. Here the safe design is
also the fast one: pooling is kept, and leakage is impossible by construction
rather than by discipline.

Why no Supabase SDK at all (recorded in DECISIONS.md): it constrains
`httpx` to <0.29, which would drag our P1-tested pin backwards; it installs
realtime, storage, functions and auth clients for a project that uses none of
them (SPEC.md section 4 cuts all four) and pays for them on every cold start;
and it offers the mutating API above. What remains is the REST contract itself,
which is small enough to read: two headers and a query string.

Tenancy is NOT enforced here. There is no `WHERE user_id = ...` anywhere in
this file, and that is the point. Row-level security in 002_rls.sql is the
single boundary; an application-level filter would be a second one, free to
drift, and would mask a policy regression by quietly returning the right answer
for the wrong reason.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any
from uuid import UUID

import httpx
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials

from app.auth import bearer_scheme, get_current_user_id
from app.config import get_settings

# --- timeouts ---------------------------------------------------------------
# All four phases set explicitly. httpx's single-number form would apply one
# value to all of them, which hides the fact that they answer different
# questions, and its default of 5s for reads is optimistic for a cross-region
# hop while 5s for a connect is generous.
#
# A hung request holds a threadpool worker for its whole duration (the
# dependency and the routes that will use it are sync), and a free-tier
# instance has few workers, so every phase is bounded.
CONNECT_TIMEOUT_SECONDS = 5.0
READ_TIMEOUT_SECONDS = 10.0
WRITE_TIMEOUT_SECONDS = 10.0
POOL_TIMEOUT_SECONDS = 5.0

# Retries are off, explicitly rather than by relying on httpx's default.
#
# httpx only ever retries connection establishment, never a request that was
# sent -- but even that is wrong here. PostgREST writes are not idempotent, so
# a retried POST risks a duplicate row, and the failure this project actually
# expects is Supabase's 7-day inactivity pause, which needs a manual resume
# from the dashboard. A retry cannot fix it and only doubles the time the
# caller waits for the same error.
TRANSPORT_RETRIES = 0

# Modest pool. A free-tier instance serves a handful of concurrent requests;
# a large pool would reserve sockets that never get used while making an
# exhausted pool harder to notice.
MAX_CONNECTIONS = 10
MAX_KEEPALIVE_CONNECTIONS = 5


class SupabaseRestError(Exception):
    """A PostgREST request that did not succeed.

    Carries the upstream status and PostgREST's machine-readable `code` and
    NOTHING else -- deliberately not `message`, `hint` or `details`. A
    PostgREST error body can name the exact GRANT statement that would be
    required, and can echo the values that were submitted; the first is schema
    intelligence and the second is user data. Neither belongs in anything that
    might be returned to a caller or written to a log.

    `upstream_status is None` means the request never got an answer: a
    connection failure, a timeout, or an exhausted pool.
    """

    def __init__(self, upstream_status: int | None, code: str | None = None):
        self.upstream_status = upstream_status
        self.code = code
        # The message is built from the two sanitised fields only, so even an
        # accidental str() of this exception cannot leak anything.
        super().__init__(f"supabase request failed (status={upstream_status}, code={code})")


def http_error_for(error: SupabaseRestError) -> HTTPException:
    """The default client-facing translation of an upstream failure.

    Two outcomes, because a client can only act on two:

    * 503 -- we never reached the database. Retrying later is reasonable.
    * 502 -- the database answered and refused. Retrying will not help.

    Upstream 4xx maps to 502 rather than being passed through, and that is a
    judgement worth defending. By the time a request reaches here the caller IS
    authenticated: Component 1 verified their token. So a 401 or 403 from
    PostgREST means our gate and the database's disagree, which is an
    integration fault on our side -- a missing grant, a policy that does not
    match the schema -- not something the caller did wrong. Reporting it as the
    caller's error would send them to re-authenticate over our bug.

    Endpoints may override this. Components 3 and 4 will map specific outcomes
    to their own responses (an absent or inaccessible row becomes 404, so the
    API never confirms that another user's row exists), which is why this
    returns an exception for a caller to raise rather than raising it itself.
    """
    if error.upstream_status is None:
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable",
        )
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail="Database error",
    )


@lru_cache
def get_http_client() -> httpx.Client:
    """Return the process-wide HTTP client, building it on first use.

    What this client carries: a base URL, the publishable key, timeouts, pool
    limits, and no retries.

    What it must never carry, now or later, is an `Authorization` header. Every
    request supplies its own; see SupabaseContext.request. The shared client
    holding only the publishable key is what makes a leak between callers
    impossible rather than merely unlikely, and tests assert that its headers
    stay free of one before, during and after use.

    The publishable key goes in `apikey` because that is the header Supabase's
    gateway reads, and it is safe to hold here precisely because it is not a
    secret -- it is designed to ship to browsers. The backend models no
    service-role key and no JWT secret (see app/config.py), so there is no
    privileged credential available to put anywhere.

    Lazy, like get_jwks_client, so importing the application opens no socket
    and a cold start does not depend on Supabase being reachable.

    KNOWN TEMPORARY BEHAVIOUR, by decision rather than oversight: nothing
    closes this client. It lives for the life of the process and its sockets
    are released when the process exits. The correct fix is a FastAPI
    `lifespan` handler calling `client.close()` on shutdown, deferred to the
    component that edits app/main.py to register routers, so that this one does
    not touch the application object at all. The cost of waiting is bounded --
    an unclosed pool at process exit, which the OS reclaims.
    """
    settings = get_settings()
    return httpx.Client(
        # PostgREST lives under /rest/v1 on the same project URL the issuer and
        # JWKS URL are derived from, so there is still one source of truth for
        # the project's identity.
        base_url=f"{settings.supabase_url.rstrip('/')}/rest/v1",
        headers={"apikey": settings.supabase_publishable_key},
        timeout=httpx.Timeout(
            connect=CONNECT_TIMEOUT_SECONDS,
            read=READ_TIMEOUT_SECONDS,
            write=WRITE_TIMEOUT_SECONDS,
            pool=POOL_TIMEOUT_SECONDS,
        ),
        limits=httpx.Limits(
            max_connections=MAX_CONNECTIONS,
            max_keepalive_connections=MAX_KEEPALIVE_CONNECTIONS,
        ),
        transport=httpx.HTTPTransport(retries=TRANSPORT_RETRIES),
    )


@dataclass(frozen=True, slots=True)
class SupabaseContext:
    """One authenticated caller, for the duration of one request.

    Frozen, so neither identity can be reassigned after the dependency built
    it. Created per request and dropped when the response is sent: it is never
    cached, never module-level, and never a default argument value.

    `token` is declared `repr=False`, which is not cosmetic. A frozen
    dataclass's generated __repr__ would otherwise print the bearer token in
    full, and that repr appears in any log line, assertion failure or traceback
    frame that happens to include this object. Excluding it means the usual
    accidents cannot leak a credential.
    """

    user_id: UUID
    token: str = field(repr=False)

    def _send(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: Any | None = None,
        prefer: str | None = None,
    ) -> httpx.Response:
        """Make one PostgREST request as this caller and return the raw response.

        Extracted from `request` so that `count` below can read a response
        HEADER, which `request` cannot expose without changing its return
        contract and every existing caller with it. Nothing else moved: the
        header assembly, the single outbound call and the exception handling are
        the ones `request` has always used, and `request` now calls this and
        parses the result exactly as before.

        The caller's token is attached here, as an argument to this single
        call. httpx merges per-request headers into the outbound request
        without writing them back to the client, so the shared client is
        unchanged by this and the next caller's request is unaffected.

        Raises SupabaseRestError(None) and nothing else on a transport failure.
        No httpx exception escapes, because httpx attaches the originating
        request -- headers included -- to its exceptions, and an unhandled one
        would put the bearer token into a traceback. `from None` suppresses the
        chain that would carry that request object along with it.

        A non-success STATUS is not raised here: `request` and `count` need to
        read the body and the headers of a failed response respectively, so
        each interprets the status itself.
        """
        headers = {"Authorization": f"Bearer {self.token}"}
        if prefer is not None:
            headers["Prefer"] = prefer

        try:
            return get_http_client().request(
                method,
                path,
                params=params,
                json=json,
                headers=headers,
            )
        except httpx.HTTPError:
            # Covers connect failures, timeouts, pool exhaustion and protocol
            # errors alike. They are indistinguishable to a caller -- in every
            # case we have no answer from the database -- so they collapse to
            # one outcome rather than a taxonomy nobody can act on.
            raise SupabaseRestError(None) from None

    def count(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> int:
        """Count the rows matching `params` without transferring them.

        Added for P3's per-user daily ask limit, which is enforced by counting
        rows rather than by a counter column: there is no counter to race on,
        and the same rows are the audit trail.

        The count arrives in PostgREST's `Content-Range` response header, which
        is why this cannot be built on `request` -- that returns the parsed body
        and discards the response, headers included. The same gap is noted at
        delete_application in routers/applications.py, which has to infer an
        affected-row count from a returned representation for want of this.

        `limit=1` rather than a `Range: 0-0` header, so this uses only the
        arguments `_send` already takes and adds no header plumbing: the count
        is of everything the filter matches regardless, and the limit only
        bounds what comes back with it. `select=id` keeps that one row as small
        as the table allows.

        No tenancy filter, here or in `params` from any caller: row-level
        security scopes the count to the caller through the forwarded token,
        exactly as it scopes every other read in this module.

        Raises SupabaseRestError, like everything else here, so `http_error_for`
        and existing handling apply unchanged. A count that cannot be read is
        reported with the code "NOCOUNT" -- deliberately an error rather than a
        zero, because a quota that reads a broken count as "nothing used yet"
        hands out an unlimited allowance.
        """
        query: dict[str, Any] = dict(params or {})
        query["select"] = "id"
        query["limit"] = "1"

        response = self._send("GET", path, params=query, prefer=COUNT_PREFER)

        if not response.is_success:
            raise SupabaseRestError(
                response.status_code, _postgrest_code(response)
            ) from None

        total = _content_range_total(response.headers.get("Content-Range"))
        if total is None:
            raise SupabaseRestError(response.status_code, "NOCOUNT")
        return total

    def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: Any | None = None,
        prefer: str | None = None,
    ) -> Any:
        """Make one PostgREST request as this caller, and return its JSON.

        The caller's token is attached here, as an argument to this single
        call. httpx merges per-request headers into the outbound request
        without writing them back to the client, so the shared client is
        unchanged by this and the next caller's request is unaffected.

        `params` values are passed to httpx rather than interpolated into the
        path, so they are URL-encoded. PostgREST reads filters out of the query
        string (`status=eq.applied`), which makes unencoded interpolation a way
        to inject filter syntax; letting httpx build the query closes that.

        Returns parsed JSON, or None for a response with no body (204, or an
        empty 200 from a write without `Prefer: return=representation`).

        Raises SupabaseRestError and nothing else. No httpx exception escapes,
        because httpx attaches the originating request -- headers included -- to
        its exceptions, and an unhandled one would put the bearer token into a
        traceback. Every raise below uses `from None` for the same reason: it
        suppresses the exception chain that would carry that request object
        along with it.
        """
        response = self._send(
            method, path, params=params, json=json, prefer=prefer
        )

        if response.is_success:
            if not response.content:
                return None
            try:
                return response.json()
            except ValueError:
                # A 2xx that is not JSON means we are not talking to the API we
                # think we are. Treated as an upstream failure, not parsed
                # hopefully.
                raise SupabaseRestError(response.status_code) from None

        raise SupabaseRestError(response.status_code, _postgrest_code(response)) from None


# The only shape a `code` may have to be kept: 1 to 16 uppercase alphanumeric
# characters. That covers both families this API can produce -- Postgres
# SQLSTATE values, which are five characters of digits and uppercase letters
# ("42501", "22P02", "23505"), and PostgREST's own codes ("PGRST116") -- with
# room to spare and no room for prose.
#
# re.fullmatch rather than a pattern anchored with ^...$: `$` also matches
# immediately before a trailing newline, so "42501\n" would pass an anchored
# pattern. fullmatch has no such edge, which is the point of choosing it here.
_POSTGREST_CODE_PATTERN = re.compile(r"[A-Z0-9]{1,16}")

# The Prefer value that makes PostgREST compute a row count and return it in
# Content-Range. `count=exact` rather than `planned` or `estimated`: those two
# answer with the planner's guess, and a quota cannot be enforced on a guess.
COUNT_PREFER = "count=exact"

# Content-Range as PostgREST sends it for a counted request: "0-0/7" when rows
# matched, "*/0" when none did. The total is the only part read.
#
# A total of "*" means the count was NOT computed -- which is what `planned` or
# `estimated` can answer with, and what an upstream that ignored the Prefer
# header would send. The pattern requires digits there, so that case falls
# through to None and becomes an error rather than a number.
#
# re.fullmatch for the same reason as the code pattern above: `$` would also
# match before a trailing newline.
_CONTENT_RANGE_PATTERN = re.compile(r"(?:\*|\d+-\d+)/(\d+)")


def _content_range_total(header: str | None) -> int | None:
    """Extract the total from a Content-Range header, or None if unusable.

    Like `_postgrest_code`, this is UNTRUSTED input arriving over the network
    from a service we do not run, so it is matched against a bounded format
    rather than split on "/" and passed to int(). Returns None for an absent
    header, an uncomputed total, or anything that is not the documented shape --
    a gateway error page, for instance, which is not PostgREST speaking at all.

    None rather than a raise so the single caller decides what an unreadable
    count means; it raises.
    """
    if not header:
        return None
    match = _CONTENT_RANGE_PATTERN.fullmatch(header.strip())
    if match is None:
        return None
    return int(match.group(1))


def _postgrest_code(response: httpx.Response) -> str | None:
    """Extract PostgREST's `code` from an error body, and only `code`.

    The body also holds `message`, `hint` and `details`. None of them is read,
    here or anywhere: see the note on SupabaseRestError. `code` is a short
    machine-readable token ("42501"), useful for deciding what to do.

    Everything in this body is UNTRUSTED input. It arrives over the network
    from a service we do not run, so `code` is validated against a strict
    bounded format rather than taken on faith: anything that is not 1 to 16
    uppercase alphanumeric characters is discarded and None is returned.

    Two reasons that matters, even though this value is never returned to a
    client today. It is the one field that survives sanitisation, so it is the
    one field that could carry attacker- or incident-controlled text into a log
    line, an exception message, or a future endpoint that branches on it -- an
    unbounded string there means log injection and a possible denial-of-service
    by sheer size. And discarding a malformed code loses nothing: a value we
    cannot recognise is a value we could not have acted on anyway.

    Returns None for a body that is not JSON, is not an object, carries no
    string `code`, or carries one that fails the format check -- a gateway
    error page, for instance, which is not PostgREST speaking at all.
    """
    try:
        body = response.json()
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    code = body.get("code")
    if not isinstance(code, str):
        return None
    return code if _POSTGREST_CODE_PATTERN.fullmatch(code) else None


def get_supabase(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    user_id: UUID = Depends(get_current_user_id),
) -> SupabaseContext:
    """Build the request-scoped context for a verified caller.

    The dependency on get_current_user_id is load-bearing, not decorative. It
    makes verification a precondition in the dependency graph: an absent,
    malformed, expired or badly signed token raises 401 while dependencies are
    being resolved, so the route body never runs and no outbound database
    request is ever constructed. The token forwarded to Supabase is therefore
    always one we have already verified ourselves -- never a bearer string
    taken on trust from a header.

    Both halves of the caller's identity are bundled here so a handler takes
    one parameter instead of two: `token` for the forwarded request, `user_id`
    for our own bookkeeping (the per-user daily rate limit in P3 counts rows by
    it). FastAPI resolves `bearer_scheme` once per request and caches it, so
    this and get_current_user_id see the same credentials object.
    """
    return SupabaseContext(user_id=user_id, token=credentials.credentials)
