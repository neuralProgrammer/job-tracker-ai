"""Request and response models for the AI endpoints, plus the response schema
sent to Gemini.

Kept in their own module rather than added to the application schemas: P3 adds a
file instead of editing a P2 one, so a reviewer can see exactly what the AI layer
introduced.

Two validation ideas run through everything here:

* **Untrusted input is bounded before it is used.** A pasted job description and
  a copilot question both arrive from a browser, so each has a minimum and a
  maximum length enforced by the schema. An over-long paste is rejected with a
  422 before a single token is spent.

* **Invalid model output is rejected whole, never salvaged.** ``ExtractedFields``
  forbids unknown keys and will not coerce a number into a string, so a response
  that does not match the contract raises ``ValidationError`` rather than
  yielding a half-filled form. The route turns that into ``ok=false`` with every
  field empty, which is honest: the user types the form manually. Accepting the
  valid half of a malformed payload would put model output the contract rejected
  in front of a user as though it had been verified.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------
# A real job description runs a few thousand characters. 20k leaves generous
# headroom while bounding tokens, latency and the blast radius of a paste; the
# minimum rejects an accidental empty or one-word submit before it costs a call.
MIN_SOURCE_TEXT_CHARS = 30
MAX_SOURCE_TEXT_CHARS = 20_000

# A question about one's own applications is a sentence, not an essay.
MIN_QUESTION_CHARS = 3
MAX_QUESTION_CHARS = 500

# Extracted values are short by nature. These are also what the database
# tolerates comfortably as plain text columns.
MAX_SHORT_FIELD_CHARS = 200
MAX_URL_CHARS = 2_000

# Copilot answers are brief by instruction; the cap stops a runaway generation
# from being persisted to conversations.
MAX_ANSWER_CHARS = 4_000

ShortText = Annotated[str, Field(max_length=MAX_SHORT_FIELD_CHARS)]
UrlText = Annotated[str, Field(max_length=MAX_URL_CHARS)]


def _blank_to_none(value: Any) -> Any:
    """Strip a string and turn what is left of an empty one into ``None``.

    Runs in ``mode="before"``, so stripping happens *first* and the length
    constraints then apply to the trimmed value rather than to padding.

    This is also what lets the Gemini response schema stay simple: the model is
    told to return an empty string for anything the posting does not state, and
    that empty string becomes ``None`` here. No reliance on the provider
    honouring a nullable type.
    """
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return value


def _strip(value: Any) -> Any:
    """Strip a string, leaving the rest to the field's own constraints."""
    if isinstance(value, str):
        return value.strip()
    return value


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
class ExtractedFields(BaseModel):
    """The four fields extraction may fill, each optional.

    Exactly four, and no more: ``notes`` is deliberately excluded because notes
    are included in the copilot grounding prompt, so filling them with model
    output would feed model output back into a later prompt. ``status`` is
    excluded because a job posting cannot know where the user stands with it.

    ``extra="forbid"`` means a model that invents a key fails validation instead
    of having it quietly dropped -- the difference between noticing a contract
    drift and shipping past it.
    """

    model_config = ConfigDict(extra="forbid")

    company: ShortText | None = None
    role: ShortText | None = None
    location: ShortText | None = None
    job_url: UrlText | None = None

    _normalise = field_validator("*", mode="before")(_blank_to_none)

    @field_validator("job_url")
    @classmethod
    def _require_http_scheme(cls, value: str | None) -> str | None:
        """Accept only an absolute http(s) URL.

        The frontend renders this as a link, so this is the one extracted value
        that could become executable if the model returned, say, a ``javascript:``
        URL. A scheme allow-list is checked here rather than trusted downstream.
        """
        if value is None:
            return None
        parts = urlsplit(value)
        if parts.scheme.lower() not in {"http", "https"} or not parts.netloc:
            raise ValueError("job_url must be an absolute http or https URL")
        return value


class ExtractRequest(BaseModel):
    """Body of ``POST /api/ai/extract``: one pasted job description.

    The text is untrusted third-party content. It is bounded here and fenced in
    the prompt builder; it never reaches a copilot prompt.
    """

    model_config = ConfigDict(extra="forbid")

    source_text: Annotated[
        str,
        Field(min_length=MIN_SOURCE_TEXT_CHARS, max_length=MAX_SOURCE_TEXT_CHARS),
    ]

    _clean = field_validator("source_text", mode="before")(_strip)


class ExtractResponse(BaseModel):
    """Body of a successful or degraded ``POST /api/ai/extract``.

    This endpoint answers 200 even when Gemini fails: ``ok=false`` with empty
    fields and a human-readable ``message``. Extraction has a working manual
    fallback -- typing the form -- so degrading beats erroring.

    ``extracted`` carries the raw model payload so the client can post it back
    when the user confirms, where it is stored as the audit receipt on the row.
    """

    ok: bool
    fields: ExtractedFields
    extracted: dict[str, Any] | None = None
    message: str | None = None


# ---------------------------------------------------------------------------
# Copilot
# ---------------------------------------------------------------------------
class AskRequest(BaseModel):
    """Body of ``POST /api/ai/ask``: one question about the user's own rows.

    ``min_length`` is applied after stripping, so whitespace alone is rejected.
    Three characters rather than one: a one-character question cannot be
    answered and would still spend a call from the daily allowance.
    """

    model_config = ConfigDict(extra="forbid")

    question: Annotated[
        str,
        Field(min_length=MIN_QUESTION_CHARS, max_length=MAX_QUESTION_CHARS),
    ]

    _clean = field_validator("question", mode="before")(_strip)


class UsageSummary(BaseModel):
    """The daily copilot allowance as the client sees it.

    Counts ``ask`` calls only -- extraction is recorded but does not consume the
    allowance -- which is why the field is named for questions rather than calls.
    Populated by the quota component; declared here so the response contracts
    that carry it are defined in one place.
    """

    limit: int
    used: int
    remaining: int
    resets_at: datetime


class ConversationOut(BaseModel):
    """One past copilot exchange, as GET /api/ai/conversations returns it.

    This model is also the column list sent to PostgREST: routers/ai.py builds
    its `select=` from these field names, exactly as the applications router
    does from ApplicationOut, so the two cannot drift.

    `user_id` is absent and must stay absent. It is in the table, but a client
    asking for its own rows has no use for an id it already is, and selecting
    it would put an identifier in every response for nothing.

    `extra="ignore"` matches ApplicationOut: a column added to the table later
    does not break this endpoint.
    """

    model_config = ConfigDict(extra="ignore")

    id: UUID
    question: str
    answer: str
    created_at: datetime


class AskResponse(BaseModel):
    """Body of a successful ``POST /api/ai/ask``.

    ``grounded_rows`` and ``truncated`` exist because the prompt is capped at the
    most recently updated applications. When rows are dropped the user is told,
    rather than being left to assume an answer covered everything.

    ``id`` and ``created_at`` are the persisted conversation row, so the client
    can append to its history without another request.
    """

    id: UUID
    created_at: datetime
    answer: Annotated[str, Field(max_length=MAX_ANSWER_CHARS)]
    grounded_rows: int
    truncated: bool
    usage: UsageSummary


# ---------------------------------------------------------------------------
# The schema sent to Gemini
# ---------------------------------------------------------------------------
# Hand-written rather than generated from ExtractedFields. Pydantic's JSON
# schema for an optional field emits anyOf/$defs/title, which is more than the
# provider's accepted subset; writing the four keys out is shorter and leaves
# nothing to guess. A test asserts these property names match the model's
# fields, so the two cannot drift apart silently.
#
# Every key is required and typed plain "string" -- not nullable. The model is
# told in the prompt to return an empty string for anything the posting does not
# state, and _blank_to_none turns that into None. That keeps this schema inside
# the simplest, most widely supported shape instead of depending on how the
# provider handles a nullable type.
EXTRACTION_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "company": {"type": "string"},
        "role": {"type": "string"},
        "location": {"type": "string"},
        "job_url": {"type": "string"},
    },
    "required": ["company", "role", "location", "job_url"],
    "propertyOrdering": ["company", "role", "location", "job_url"],
}
