"""Request and response models for the applications API.

Three models and one type alias. They do two jobs: turn a malformed request
into a 422 the caller can act on, and decide exactly which columns leave this
service.

Validation here is not the tenancy boundary and does not pretend to be. Row
ownership is enforced by row-level security in 002_rls.sql, and the database's
own CHECK constraints remain the authority on what may be stored. What these
models buy is a better failure: a bad status caught here is a 422 naming the
field, where the same value sent onward would come back as PostgREST's generic
refusal and surface as our opaque 502.
"""

import json
from datetime import datetime
from typing import Annotated, Any, Literal, Optional
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from app.ai_schemas import MAX_SOURCE_TEXT_CHARS

# The five values 001_schema.sql permits:
#   check (status in ('saved','applied','interview','offer','rejected'))
#
# Duplicated between code and SQL deliberately. The database stays the
# enforcer; this alias exists so a bad value never becomes a round trip. Adding
# a sixth status means editing both -- which is the one-line migration the
# text-and-CHECK decision in DECISIONS.md bought instead of ALTER TYPE.
ApplicationStatus = Literal["saved", "applied", "interview", "offer", "rejected"]

# Caps on the free-text columns. The columns themselves are unbounded `text`,
# so without these a single request could store megabytes -- free storage
# exhaustion on a free tier. The API is therefore stricter than the schema,
# which is a deliberate asymmetry: tightening the columns would mean a
# migration, and these bounds are generous for what the fields hold.
COMPANY_MAX_LENGTH = 200
ROLE_MAX_LENGTH = 200
LOCATION_MAX_LENGTH = 200
JOB_URL_MAX_LENGTH = 2000
NOTES_MAX_LENGTH = 10_000

# The pasted job description, stored on create so extraction is not re-run when
# an application is reopened.
#
# Imported from app/ai_schemas.py rather than restated, so the limit on what we
# SEND to Gemini and the limit on what we STORE cannot drift apart. If they did,
# a user could extract a job description successfully and then be refused when
# saving it -- the same text accepted by one endpoint and rejected by the next.
SOURCE_TEXT_MAX_LENGTH = MAX_SOURCE_TEXT_CHARS

# `extracted` is a receipt of raw model output, so its SHAPE is deliberately
# not constrained: the point of a receipt is to record what the model actually
# returned, including a key we did not expect. Its SIZE must be, because the
# column is jsonb and the value is client-supplied -- without a bound, a single
# create could store megabytes on a free tier.
#
# Measured against the serialised form rather than the key count, since that is
# what the database stores and what crosses the network.
EXTRACTED_MAX_SERIALIZED_LENGTH = 20_000

# Schemes a stored link may use. The Expo frontend renders job_url as a link,
# so this is an XSS control rather than tidiness: `javascript:` and `data:`
# URLs execute when followed.
ALLOWED_URL_SCHEMES = ("http", "https")

def validate_job_url_value(value: Optional[str]) -> Optional[str]:
    """Require an absolute http(s) URL, and return it exactly as given.

    Shared by ApplicationCreate and ApplicationUpdate so both enforce the
    identical rule. Extracted mechanically in P2 component 4b: the logic and
    these notes are unchanged from the create-only version, because the notes
    are the record of what was measured rather than commentary.

    The input string is preserved byte for byte -- no normalisation, no
    added trailing slash, no lower-cased host. A link the user pasted is
    what they should get back.

    The whitespace and control-character check comes FIRST, and it is not
    belt-and-braces: urlsplit strips leading whitespace and ASCII
    newlines/tabs before parsing, so a scheme check alone accepts strings
    that a parser and a storage layer would disagree about. Verified, not
    assumed:

      urlsplit(" https://example.com")            -> scheme 'https'
      urlsplit("https://example.com/\\nSet-Cookie: x") -> scheme 'https',
                                                      netloc 'example.com'
      urlsplit("https://exa mple.com/jobs")       -> netloc 'exa mple.com'

    Each of those would pass a scheme-and-host check while storing
    whitespace, an embedded newline, or a malformed host. Since the value
    is stored verbatim and may later reach a log line or a rendered link,
    the whitespace rejection is what makes "preserve the original" safe.

    It also catches obfuscation on the way in: "java\\nscript:alert(1)"
    parses with scheme 'javascript' because urlsplit removes the newline,
    and is rejected here before the scheme check would even see it.
    """
    if value is None:
        return None

    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise ValueError(
            "must not contain whitespace or control characters; "
            "percent-encode them instead"
        )

    # urlsplit itself raises on a malformed authority -- a bracketed host
    # that is not a valid IPv6 address, for instance ("https://[::1/" ->
    # ValueError: Invalid IPv6 URL). Caught and re-raised as a plain
    # ValueError so Pydantic renders it as an ordinary 422 field error
    # rather than letting a stdlib exception escape the validator.
    try:
        parts = urlsplit(value)
    except ValueError:
        raise ValueError("is not a parseable URL") from None

    if parts.scheme.lower() not in ALLOWED_URL_SCHEMES:
        raise ValueError("must be an absolute http:// or https:// URL")

    # `hostname`, NOT `netloc`. A non-empty netloc does not mean there is a
    # host: the authority may be nothing but userinfo or a port. Measured,
    # because it is not obvious --
    #
    #   urlsplit("https://@/")      netloc '@'      hostname None
    #   urlsplit("https://user@/")  netloc 'user@'  hostname None
    #   urlsplit("https://:80/")    netloc ':80'    hostname None, port 80
    #
    # all three pass a `not parts.netloc` check, and the last one even
    # yields a valid port. A URL with no host cannot be fetched and must
    # not be stored as if it could.
    #
    # hostname can raise as well, for a bracketed host that is not an IP.
    try:
        hostname = parts.hostname
    except ValueError:
        raise ValueError("has an invalid host") from None
    if not hostname:
        raise ValueError("must include a host, e.g. https://example.com/jobs/1")

    # Accessing .port is what validates it; urlsplit does no port checking
    # of its own, so an unreachable port sails through unless the property
    # is touched:
    #
    #   urlsplit("https://example.com:99999/")  -> .port raises ValueError
    #   urlsplit("https://example.com:abc/")    -> .port raises ValueError
    #
    # The value is discarded -- the access is the check. Assigned to `_`
    # rather than left as a bare expression so it reads as deliberate and
    # no linter prunes it as a statement with no effect.
    try:
        _ = parts.port
    except ValueError:
        raise ValueError("has an invalid port; expected a number in 0-65535") from None

    # The ORIGINAL string, never anything derived from parsing. `hostname`
    # above is lower-cased by urlsplit and `parts` may normalise in other
    # ways; none of that reaches what is stored.
    return value


class ApplicationCreate(BaseModel):
    """Body of POST /api/applications.

    `extra="forbid"`, so an unknown field is a 422 rather than a silent
    discard. That matters most for `user_id`: Pydantic's default would drop it
    quietly and return 201, telling the caller their request succeeded when the
    part they cared about was ignored. Refusing is honest, and it means the
    "clients cannot claim another user's id" guarantee is visible in the API's
    behaviour and not only in the column default.

    `source_text` and `extracted` are accepted here as of P3, and ONLY here.
    They are how the extraction flow's output is persisted: /api/ai/extract
    returns fields for the user to review and saves nothing, and this endpoint
    is what stores them once the user confirms. That ordering is the whole
    design -- extraction never writes an application, so a model's reading of a
    job posting cannot become a stored row without a human saying so.

    Neither field is accepted by ApplicationUpdate or returned by
    ApplicationOut; see the notes on both.
    """

    model_config = ConfigDict(extra="forbid")

    # Whitespace handling is per field, not model-wide, and the split is
    # deliberate.
    #
    # company, role and location are identifiers: surrounding whitespace in
    # them is always accidental, and stripping is what lets "   " be rejected
    # as empty rather than stored as a blank string. StringConstraints strips
    # BEFORE applying min_length, which is what makes that work (verified).
    #
    # notes and job_url are NOT stripped. notes is free-form prose where
    # trailing whitespace may be intentional. job_url must be preserved byte
    # for byte, so whitespace in it is rejected outright by the validator below
    # rather than silently removed -- a model-wide strip_whitespace would
    # quietly repair " https://..." into a valid URL and store the repaired
    # version, which is the normalisation this field must not do.
    company: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=COMPANY_MAX_LENGTH)
    ]
    role: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=ROLE_MAX_LENGTH)
    ]
    location: Optional[
        Annotated[str, StringConstraints(strip_whitespace=True, max_length=LOCATION_MAX_LENGTH)]
    ] = None
    job_url: Optional[Annotated[str, Field(max_length=JOB_URL_MAX_LENGTH)]] = None
    notes: Optional[Annotated[str, Field(max_length=NOTES_MAX_LENGTH)]] = None
    status: Optional[ApplicationStatus] = None

    # Not stripped, for the same reason notes is not: this is the user's pasted
    # text and it is stored verbatim. It is also untrusted third-party content,
    # which is why it never enters a copilot prompt and is never selected back
    # out of the table -- see app/prompts.py and ApplicationOut below.
    source_text: Optional[
        Annotated[str, Field(max_length=SOURCE_TEXT_MAX_LENGTH)]
    ] = None

    extracted: Optional[dict[str, Any]] = None

    @field_validator("job_url")
    @classmethod
    def validate_job_url(cls, value: Optional[str]) -> Optional[str]:
        """Delegates to the shared validator; see validate_job_url_value."""
        return validate_job_url_value(value)

    @field_validator("extracted")
    @classmethod
    def validate_extracted(cls, value: Optional[dict]) -> Optional[dict]:
        """Bound the receipt's size without constraining its shape.

        The type already requires a JSON object, so this adds the one check the
        type cannot: that the value does not serialise to something enormous.
        The column is jsonb and the value is client-supplied, so an unbounded
        blob here is free storage exhaustion.

        Size is measured on the serialised form because that is what is stored
        and what crosses the network. Nesting depth is NOT checked: anything
        that fits inside the size cap is something jsonb handles without
        trouble, and a depth rule would be a second limit to explain for no
        additional protection.

        json.dumps can still raise for a value that is a dict but holds
        something unserialisable; that is re-raised as a plain ValueError so
        Pydantic renders it as an ordinary 422 rather than letting a TypeError
        escape the validator.
        """
        if value is None:
            return None

        try:
            serialised = json.dumps(value, separators=(",", ":"))
        except (TypeError, ValueError):
            raise ValueError("must be a JSON object of serialisable values") from None

        if len(serialised) > EXTRACTED_MAX_SERIALIZED_LENGTH:
            raise ValueError(
                "must serialise to at most "
                f"{EXTRACTED_MAX_SERIALIZED_LENGTH} characters"
            )
        return value

    def to_insert_payload(self) -> dict:
        """The JSON body for the PostgREST insert.

        `exclude_unset` and `exclude_none` together, which is what lets the
        database's column defaults fire: a key that is absent gets its default
        (`status` -> 'saved', and `user_id` -> auth.uid()), while an explicit
        null would be assigned as a value and rejected by NOT NULL.

        `exclude_none` is safe HERE and must not be copied into the PATCH
        handler in component 4. On create, every nullable column's default is
        NULL anyway, so dropping an explicit `"notes": null` reaches the same
        stored value. On update it would be a bug: it would make clearing a
        field impossible, silently turning "set notes to empty" into "leave
        notes alone".

        `user_id` cannot appear here regardless of flags -- this model defines
        no such field, and extra="forbid" rejects the request before it gets
        this far.
        """
        return self.model_dump(exclude_unset=True, exclude_none=True, mode="json")


# Columns that are NOT NULL in 001_schema.sql and therefore cannot be cleared
# by a PATCH. Kept as a tuple next to the model that enforces it so the rule
# and its reason stay together: `company text not null`, `role text not null`,
# `status text not null default 'saved'`.
NON_NULLABLE_UPDATE_FIELDS = ("company", "role", "status")


class ApplicationUpdate(BaseModel):
    """Body of PATCH /api/applications/{id}.

    Every field is optional, because a PATCH supplies only what changes. That
    makes three states possible per field, and all three mean something
    different:

        absent        -> leave the stored value alone
        a value       -> set it
        explicit null -> clear it, if the column allows null

    Pydantic's types cannot express the third distinction on their own: a
    field typed Optional accepts null whether or not the client meant it, and
    a field that is merely absent arrives as None as well. So the separation is
    made with `model_fields_set`, which holds only the keys the client actually
    sent, in the validator below.

    `extra="forbid"` for the same reason as on create, and with more at stake
    here: a PATCH carrying `user_id` must be refused, not quietly stripped and
    answered with 200 as though the caller's request had been honoured.
    `id`, `created_at`, `updated_at`, `source_text` and `extracted` are
    refused on the same grounds -- the first three are server-managed, and the
    last two are create-only. P3 added them to ApplicationCreate and
    deliberately not here: the receipt records what was extracted when the row
    was made, so letting a PATCH rewrite it would make it a receipt for
    nothing. Re-pasting a different job description means a new application,
    not an edit to this one's provenance.
    """

    model_config = ConfigDict(extra="forbid")

    # Whitespace handling mirrors ApplicationCreate exactly: company, role and
    # location are identifiers where surrounding whitespace is accidental, so
    # they are stripped and a blank value fails min_length. notes and job_url
    # are left byte for byte -- notes because trailing whitespace may be
    # intentional in prose, job_url because it must be preserved exactly and
    # whitespace in it is rejected outright by the shared validator.
    company: Optional[
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=COMPANY_MAX_LENGTH)]
    ] = None
    role: Optional[
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=ROLE_MAX_LENGTH)]
    ] = None
    location: Optional[
        Annotated[str, StringConstraints(strip_whitespace=True, max_length=LOCATION_MAX_LENGTH)]
    ] = None
    job_url: Optional[Annotated[str, Field(max_length=JOB_URL_MAX_LENGTH)]] = None
    notes: Optional[Annotated[str, Field(max_length=NOTES_MAX_LENGTH)]] = None
    status: Optional[ApplicationStatus] = None

    @field_validator("job_url")
    @classmethod
    def validate_job_url(cls, value: Optional[str]) -> Optional[str]:
        """The identical rule create uses; see validate_job_url_value.

        Identical by construction rather than by inspection -- both models call
        the same function, so the two cannot drift apart. Note that None still
        passes through: clearing job_url is legitimate, and the shared
        validator returns None unchanged.
        """
        return validate_job_url_value(value)

    @model_validator(mode="after")
    def check_patch_is_meaningful(self) -> "ApplicationUpdate":
        """Two rules that the field types cannot carry on their own.

        FIRST: a PATCH must change something. An empty body -- `{}`, or a body
        whose every key was omitted -- is rejected here, which means 422 with
        no outbound request at all. A client sending it has a bug, and
        answering 200 would report success for a request that asked for
        nothing. It also means we never hand PostgREST an update with no SET
        clause, whose behaviour varies by version.

        SECOND: the three NOT NULL columns cannot be cleared. `null` for
        company, role or status would be assigned as a value and rejected by
        the constraint, surfacing as our opaque 502 -- a database error for
        what is really a malformed request. Caught here it is a 422 that names
        the field.

        `model_fields_set` is what makes the second rule possible: it holds
        only the keys the client actually sent, so a field that is merely
        absent (and therefore also None) is left alone, while one explicitly
        sent as null is refused.
        """
        if not self.model_fields_set:
            raise ValueError(
                "must supply at least one field to update"
            )

        for field in NON_NULLABLE_UPDATE_FIELDS:
            if field in self.model_fields_set and getattr(self, field) is None:
                raise ValueError(f"{field} cannot be set to null")

        return self

    def to_update_payload(self) -> dict:
        """The JSON body for the PostgREST update.

        `exclude_unset=True` and -- deliberately -- NOT `exclude_none`. This is
        the exact inversion of ApplicationCreate.to_insert_payload, and the
        difference is the point of a PATCH:

          * exclude_unset drops the fields the client never mentioned, so
            PostgREST receives only the columns to change and leaves the rest
            alone. Verified against the live project before this was written: a
            single-object PATCH carrying only `status` left company, role and
            notes intact.
          * exclude_none is absent because here null is a VALUE, not a
            placeholder. `{"notes": null}` must reach the database as
            `notes = null` so the field is cleared. Copying create's
            exclude_none would silently turn "clear my notes" into "leave my
            notes alone" -- a request the API appears to honour and does not.

        Null is only reachable for the three nullable columns; the validator
        above has already refused it for the others.

        `user_id` cannot appear regardless: this model defines no such field,
        and extra="forbid" rejects the request long before this runs.
        """
        return self.model_dump(exclude_unset=True, mode="json")


class ApplicationOut(BaseModel):
    """One application, as this API returns it.

    This model is also the column list sent to PostgREST: applications.py
    builds its `select=` from these field names, so the two cannot drift. Add a
    field here and it is fetched; remove one and it stops crossing the network.

    `source_text` and `extracted` are absent on purpose, and their absence is
    enforced in both places. `source_text` is a pasted job description --
    untrusted third-party text, and large -- and `extracted` is a raw model
    receipt that SPEC.md says business logic never reads. Returning either in
    every row of a list response would ship a full job description per row
    across the Singapore-to-Tokyo hop for nothing.
    """

    model_config = ConfigDict(extra="ignore")

    id: UUID
    company: str
    role: str
    location: Optional[str] = None
    job_url: Optional[str] = None
    notes: Optional[str] = None
    status: ApplicationStatus
    created_at: datetime
    updated_at: datetime
