"""Gemini HTTP client: the only module in this backend that makes an outbound
HTTP request of its own.

Design notes, because every line here has to be explainable:

* **Synchronous, like everything else here.** app/db.py drives PostgREST with a
  pooled `httpx.Client` and every route handler is `def`, not `async def`, so
  FastAPI runs them in a threadpool where a blocking call is correct. An async
  client would force either an `async` handler -- which would then block the
  event loop on db.py's synchronous calls -- or driving a loop-bound client from
  a worker thread. One HTTP style in the codebase, and the one the rest of it
  already uses.

* **Direct REST, no Google SDK.** One call, one endpoint, one model. The SDK
  would add a large transitive tree (and an ``import google``) to wrap a single
  POST we can write in twenty lines. Writing it ourselves also means the wire
  format is visible in the tests rather than hidden behind a mock of somebody
  else's client.

* **The API key is read in exactly one function.** ``create_client`` is the
  only place that touches ``get_settings().gemini_api_key``, and it installs it
  as a default header on the client. ``generate_content`` never sees the key and
  never builds a URL that could carry it, so a leak is prevented by the shape of
  the code rather than by remembering not to.

* **The key travels in a header, never the query string.** URLs end up in proxy
  logs, error messages and exception reprs; headers do not. One of the tests
  asserts the key is absent from the request URL.

* **The client is passed in explicitly.** ``generate_content`` takes its client
  as a keyword argument instead of reaching for module state. That is what makes
  this testable with ``httpx.MockTransport`` and no fixtures, no monkeypatching
  and no global teardown order to get wrong. The module-level holder exists only
  so the FastAPI lifespan can own one long-lived client and hand it to routes
  through ``get_gemini_client``.

* **Exceptions carry a short code and nothing else.** No provider response body,
  no response headers, no prompt, no answer, no key. ``args`` is always a
  one-tuple holding that code, so neither ``str(exc)`` nor a logged ``repr`` can
  spill content we never meant to store. Provider exceptions are re-raised with
  ``from None`` for the same reason: a chained ``httpx`` traceback is noise in a
  log at best and a disclosure at worst. The exception class plus the code is
  enough to debug with, and the class name of the underlying error is logged.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Final

import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants, not configuration
# ---------------------------------------------------------------------------
# The model is pinned in code rather than read from the environment. The project
# commits to one Flash-Lite model -- one model, one client, no routing -- so the
# identifier is a property of the design, not something that varies per
# deployment. Pinning it also means a misconfigured environment cannot silently
# point the app at a model with a far smaller daily quota and exhaust it.
#
# An explicit version, never a "-latest" alias: an alias would move the model
# underneath us between deploys.
GEMINI_MODEL: Final[str] = "gemini-3.5-flash-lite"

GEMINI_BASE_URL: Final[str] = "https://generativelanguage.googleapis.com/v1beta"

# Bounded on every axis. Connect and read are the two that matter here: Render
# and the Supabase project sit in different regions and the free tier is slow to
# wake, so a hung provider call must fail rather than hold a worker open.
CONNECT_TIMEOUT: Final[float] = 5.0
READ_TIMEOUT: Final[float] = 20.0
WRITE_TIMEOUT: Final[float] = 5.0
POOL_TIMEOUT: Final[float] = 5.0

# finishReason values that mean the model refused rather than failed. Treated
# separately from a malformed response because the caller's user-facing message
# differs: "that was blocked" is not "the AI is down".
_BLOCKING_FINISH_REASONS: Final[frozenset[str]] = frozenset(
    {"SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"}
)

# Provider enum values are echoed into exception codes so a log says *why*
# something was blocked. They are matched against this pattern first, so a
# provider that one day returns prose in that field cannot smuggle it into an
# exception message.
_ENUM_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Z0-9_]{1,40}$")


def _safe_enum(value: object) -> str:
    """Return an upper-case provider enum, or ``"unknown"`` if it is not one.

    Guards the one place where provider-controlled text would otherwise reach an
    exception code.
    """
    if isinstance(value, str) and _ENUM_PATTERN.match(value):
        return value
    return "unknown"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class GeminiError(Exception):
    """Base class for every failure of this module.

    ``args`` is deliberately a one-tuple containing only ``code``: a short,
    machine-readable string such as ``"timeout"`` or ``"http_503"``. Nothing
    derived from the provider's response body or from user content ever reaches
    it, which is what the error-hygiene test pins.
    """

    default_code: str = "error"

    def __init__(self, code: str | None = None) -> None:
        self.code = code or self.default_code
        super().__init__(self.code)


class GeminiUnavailable(GeminiError):
    """Transient: timeout, connection failure, or a provider 5xx."""

    default_code = "unavailable"


class GeminiQuotaExceeded(GeminiError):
    """The provider returned 429. Distinct from our own per-user daily cap."""

    default_code = "quota"


class GeminiMisconfigured(GeminiError):
    """A 4xx other than 429: bad key, unknown model, malformed request.

    Our fault, not the caller's, so the route maps this to a generic 503 rather
    than telling a user their input was wrong.
    """

    default_code = "misconfigured"


class GeminiBlocked(GeminiError):
    """The model declined to answer: safety, recitation or a blocked prompt."""

    default_code = "blocked"


class GeminiBadResponse(GeminiError):
    """The call succeeded but the body was unusable: not JSON, no candidates,
    truncated, or missing the text we asked for."""

    default_code = "bad_response"


# ---------------------------------------------------------------------------
# Client lifecycle
# ---------------------------------------------------------------------------
_client: httpx.Client | None = None


def create_client() -> httpx.Client:
    """Build the process-wide Gemini client and remember it.

    Called once from the application lifespan. Idempotent: calling it again
    returns the existing client rather than leaking a second connection pool.

    This is the only function in the codebase that reads the Gemini API key.
    """
    global _client
    if _client is not None:
        return _client

    settings = get_settings()
    _client = httpx.Client(
        headers={
            "x-goog-api-key": settings.gemini_api_key,
            "Content-Type": "application/json",
        },
        timeout=httpx.Timeout(
            connect=CONNECT_TIMEOUT,
            read=READ_TIMEOUT,
            write=WRITE_TIMEOUT,
            pool=POOL_TIMEOUT,
        ),
    )
    return _client


def close_client() -> None:
    """Close the process-wide client, if one was created.

    Safe to call when no client exists, so a lifespan that fails partway through
    startup can still run this on the way out.
    """
    global _client
    if _client is None:
        return
    client, _client = _client, None
    client.close()


def get_gemini_client() -> httpx.Client:
    """FastAPI dependency: hand the lifespan-owned client to a route.

    Raises rather than lazily constructing a client, because a missing client
    means the lifespan did not run -- a wiring bug worth surfacing, not papering
    over with a second client that nobody closes.
    """
    if _client is None:
        raise GeminiUnavailable("client_not_initialised")
    return _client


# ---------------------------------------------------------------------------
# Request construction and response parsing: pure functions
# ---------------------------------------------------------------------------
def build_payload(
    prompt: str,
    response_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a generateContent request body.

    With ``response_schema`` supplied the model is constrained to emit JSON
    matching it, which is how extraction gets typed fields instead of prose.
    Without it the model returns free text, which is what the copilot wants.
    """
    payload: dict[str, Any] = {"contents": [{"parts": [{"text": prompt}]}]}
    if response_schema is not None:
        payload["generationConfig"] = {
            "responseMimeType": "application/json",
            "responseSchema": response_schema,
        }
    return payload


def extract_text(data: dict[str, Any]) -> str:
    """Pull the generated text out of a parsed generateContent response.

    Every lookup is guarded. A shape we did not expect raises
    ``GeminiBadResponse``, never a ``KeyError`` or ``IndexError`` escaping as a
    500 -- the difference between "the AI is unavailable" and a stack trace in
    front of a reviewer.

    Pure: no network, no clock, no globals. Most of this module's failure modes
    are therefore testable without a transport at all.
    """
    # A blocked prompt comes back 200 with no candidates, so this is checked
    # before the candidate list rather than after it fails to parse.
    feedback = data.get("promptFeedback")
    if isinstance(feedback, dict) and feedback.get("blockReason"):
        raise GeminiBlocked(f"prompt_blocked:{_safe_enum(feedback.get('blockReason'))}")

    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise GeminiBadResponse("no_candidates")

    candidate = candidates[0]
    if not isinstance(candidate, dict):
        raise GeminiBadResponse("bad_candidate")

    finish_reason = candidate.get("finishReason")
    if isinstance(finish_reason, str):
        reason = finish_reason.upper()
        if reason in _BLOCKING_FINISH_REASONS:
            raise GeminiBlocked(f"blocked:{_safe_enum(reason)}")
        if reason == "MAX_TOKENS":
            # Truncated output is unusable: under a response schema it is
            # invalid JSON, and as prose it stops mid-sentence.
            raise GeminiBadResponse("truncated")

    content = candidate.get("content")
    if not isinstance(content, dict):
        raise GeminiBadResponse("no_content")

    parts = content.get("parts")
    if not isinstance(parts, list) or not parts:
        raise GeminiBadResponse("no_parts")

    # Long responses arrive split across several parts, so join rather than
    # taking parts[0] and silently dropping the rest.
    chunks = [
        part["text"]
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    ]
    text = "".join(chunks).strip()
    if not text:
        raise GeminiBadResponse("empty_text")
    return text


# ---------------------------------------------------------------------------
# The call
# ---------------------------------------------------------------------------
def generate_content(
    prompt: str,
    *,
    client: httpx.Client,
    response_schema: dict[str, Any] | None = None,
) -> str:
    """POST one generateContent request and return the generated text.

    The client is supplied by the caller: in production the lifespan-owned one
    via ``get_gemini_client``, in tests one wired to ``httpx.MockTransport``.

    Returns the raw text. Parsing it into typed fields is deliberately *not*
    done here -- that belongs with the schema that defines those fields, so this
    module stays responsible for one thing: talking to the provider.

    Raises one of the ``GeminiError`` subclasses above. Never raises an ``httpx``
    exception, and never returns an empty string.
    """
    url = f"{GEMINI_BASE_URL}/models/{GEMINI_MODEL}:generateContent"
    payload = build_payload(prompt, response_schema)

    try:
        response = client.post(url, json=payload)
    except httpx.TimeoutException as exc:
        # The exception class is safe to log (it names a failure mode, not
        # content); the exception itself is not chained on, per the module note.
        logger.warning(
            "gemini call failed: model=%s code=timeout error=%s",
            GEMINI_MODEL,
            type(exc).__name__,
        )
        raise GeminiUnavailable("timeout") from None
    except httpx.TransportError as exc:
        logger.warning(
            "gemini call failed: model=%s code=transport error=%s",
            GEMINI_MODEL,
            type(exc).__name__,
        )
        raise GeminiUnavailable("transport") from None

    status = response.status_code
    if status != 200:
        logger.warning(
            "gemini call failed: model=%s status=%s", GEMINI_MODEL, status
        )
        if status == 429:
            raise GeminiQuotaExceeded("quota")
        if 500 <= status < 600:
            raise GeminiUnavailable(f"http_{status}")
        if 400 <= status < 500:
            raise GeminiMisconfigured(f"http_{status}")
        # 1xx/2xx/3xx other than 200: not an error we can read a body out of.
        raise GeminiBadResponse(f"http_{status}")

    try:
        data = response.json()
    except ValueError:
        # json.JSONDecodeError subclasses ValueError. The undecodable body is
        # deliberately not logged or attached.
        raise GeminiBadResponse("not_json") from None

    if not isinstance(data, dict):
        raise GeminiBadResponse("not_object")

    return extract_text(data)
