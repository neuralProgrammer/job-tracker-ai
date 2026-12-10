"""The AI endpoints: copilot history and the daily allowance (P3 component 5).

Two endpoints here, and both of them are free. Neither calls Gemini, neither
writes an ai_calls row, and neither consumes any part of the twenty-question
daily allowance. That is the point of having them: SPEC.md story 9 wants the
user to see where they stand BEFORE they type, which turns "the AI is broken"
into "you have used your twenty questions today", and a reviewer can read past
answers without spending quota on a demo.

/extract and /ask are added to this same router by later components. The two
cheap endpoints land first on purpose: they prove the router is mounted, that
authentication is attached, that the quota count works end to end and that the
conversations table is readable, all without a single provider call.

Conventions follow routers/applications.py, deliberately and closely: handlers
are synchronous, the request-scoped SupabaseContext arrives by dependency,
SELECT columns are derived from the response model, SupabaseRestError goes
through http_error_for, and an upstream answer we cannot interpret is a 502
rather than a 500.

Neither endpoint filters by user. There is no `WHERE user_id = ...` in this
file and there must never be one: row-level security in 002_rls.sql is the
single tenancy boundary, and an application-level filter would be a second one,
free to drift, that would mask a policy regression by returning the right
answer for the wrong reason. The SELECT policy on `conversations` is what makes
this list the caller's own, and the same policy on `ai_calls` is what scopes
the count behind /usage.
"""

import json
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import ValidationError

from app.ai_schemas import (
    EXTRACTION_RESPONSE_SCHEMA,
    AskRequest,
    AskResponse,
    ConversationOut,
    ExtractedFields,
    ExtractRequest,
    ExtractResponse,
    UsageSummary,
)
from app.auth import get_current_user_id
from app.db import SupabaseContext, SupabaseRestError, get_supabase, http_error_for
from app.gemini import (
    GeminiBlocked,
    GeminiError,
    GeminiQuotaExceeded,
    generate_content,
    get_gemini_client,
)
from app.prompts import (
    GROUNDING_FIELDS,
    MAX_GROUNDED_ROWS,
    build_copilot_prompt,
    build_extraction_prompt,
)
from app.quota import (
    QuotaExhausted,
    QuotaUnavailable,
    build_usage_summary,
    count_ask_calls_today,
    current_utc_time,
    record_ai_call,
    require_ask_allowance,
)

# The PostgREST table this router reads for history.
CONVERSATIONS_TABLE_PATH = "/conversations"

# Derived from the response model rather than written out again, so the two
# cannot drift: a field added to ConversationOut is fetched, one removed stops
# crossing the network, and user_id is excluded in both places by construction.
CONVERSATION_SELECT_COLUMNS = ",".join(ConversationOut.model_fields)

# Newest first. `conversations` is append-only with no updated_at, so created_at
# is the only ordering that means anything, and a history list is read from the
# most recent backwards.
CONVERSATIONS_ORDER = "created_at.desc"

# History is bounded, unlike the applications list.
#
# SPEC.md leaves applications unpaginated because a job seeker has tens of rows
# and that number does not grow on its own. Conversations do: every question
# adds one, twenty a day, for as long as the account exists. An unbounded list
# would be fine this week and a slow response later, and the table is
# deliberately unindexed, so the query is a sequential scan. A default and a
# ceiling cost nothing now and prevent that.
DEFAULT_CONVERSATIONS_LIMIT = 50
MAX_CONVERSATIONS_LIMIT = 200

# --- /ask grounding -------------------------------------------------------
APPLICATIONS_TABLE_PATH = "/applications"

# The columns the copilot query may read, derived from app/prompts.py's
# allow-list rather than written out again. That is the whole point: the list
# the prompt builder renders from and the list the database is asked for are
# the SAME list, so source_text and extracted cannot reach a prompt by way of
# a query that selected too much. One edit, not two that agree today.
GROUNDING_SELECT_COLUMNS = ",".join(GROUNDING_FIELDS)

# Story 8's ordering, reused: most recently touched first, so the rows the
# copilot sees are the ones the user is actually working on.
GROUNDING_ORDER = "updated_at.desc"

# One more row than the prompt will use. Fetching exactly MAX_GROUNDED_ROWS
# would make "the user has exactly 50" and "the user has 200" indistinguishable,
# and the answer has to say when it is only covering the most recent ones.
# Asking for 51 and letting build_copilot_prompt cap at 50 is what makes the
# truncation flag honest, for the cost of one extra row.
GROUNDING_FETCH_LIMIT = MAX_GROUNDED_ROWS + 1

# What the client is told when extraction cannot produce fields. Deliberately
# the same sentence for every provider failure: a user cannot act on the
# difference between a timeout and a malformed response, and distinguishing
# them in the response body would describe our provider's state to anyone who
# asks. The manual path is always offered, because it always works.
EXTRACT_UNAVAILABLE_MESSAGE = (
    "The AI could not read this job description. Fill in the fields yourself."
)
EXTRACT_QUOTA_MESSAGE = (
    "The AI service is at its daily limit. Fill in the fields yourself."
)

# Authentication lives on the router, never on FastAPI() and never as
# middleware, so /health cannot acquire an auth requirement by accident -- the
# invariant tests/test_health.py pins.
#
# get_supabase already depends on get_current_user_id, so this is
# belt-and-braces: a route added here later that forgets to take the context is
# still protected. FastAPI caches a dependency per request, so it resolves once
# rather than twice.
router = APIRouter(
    prefix="/api/ai",
    tags=["ai"],
    dependencies=[Depends(get_current_user_id)],
)


def _bad_gateway() -> HTTPException:
    """502 for an upstream answer we cannot interpret.

    Same detail string as the applications router uses, so a client cannot tell
    which internal check rejected the response.
    """
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail="Database error",
    )


def _validated_conversation(row: object) -> ConversationOut:
    """Validate one conversations row, or fail as a 502.

    The same reasoning as _validated_row in routers/applications.py, which is
    not imported because it is private to that module and bound to
    ApplicationOut. FastAPI's response validation runs AFTER the handler
    returns, and a row that fails it raises ResponseValidationError, surfacing
    as a 500 with a stack trace. A malformed upstream response is not an
    internal error in this service -- it means the database returned something
    we cannot interpret, which is what 502 means.

    So the shape is checked while we can still choose the status code, and the
    ValidationError's detail is discarded: it would quote the offending values,
    which here are a question and an answer -- the user's own text.
    """
    try:
        return ConversationOut.model_validate(row)
    except ValidationError:
        raise _bad_gateway() from None


@router.get(
    "/conversations",
    response_model=list[ConversationOut],
    summary="List the caller's past copilot exchanges",
)
def list_conversations(
    ctx: Annotated[SupabaseContext, Depends(get_supabase)],
    limit: Annotated[
        int,
        Query(
            ge=1,
            le=MAX_CONVERSATIONS_LIMIT,
            description="How many of the most recent exchanges to return.",
        ),
    ] = DEFAULT_CONVERSATIONS_LIMIT,
) -> list[ConversationOut]:
    """Story 7: read past questions and answers, at no quota cost.

    A pure read. Nothing is written, no ai_calls row is appended and the daily
    allowance is untouched, so a reviewer can page through history as often as
    they like.

    `limit` is typed with its bounds, so an out-of-range or non-numeric value is
    a 422 raised during request parsing -- before any outbound request exists.
    It is passed through `params` rather than concatenated into the path:
    PostgREST reads both filters and limits out of the query string, which is
    what would make interpolation a way to inject them, and letting httpx build
    the query closes that.

    No ownership filter is sent. The SELECT policy in 002_rls.sql
    (`using (auth.uid() = user_id)`) is what makes this the caller's own
    history; an empty list is the honest answer for a user who has asked
    nothing yet, and is indistinguishable here from a user whose rows a policy
    would hide -- which is exactly as it should be.
    """
    params = {
        "select": CONVERSATION_SELECT_COLUMNS,
        "order": CONVERSATIONS_ORDER,
        "limit": str(limit),
    }

    try:
        rows = ctx.request("GET", CONVERSATIONS_TABLE_PATH, params=params)
    except SupabaseRestError as err:
        raise http_error_for(err) from None

    # A list endpoint must get a list. Anything else -- an object, a null, a
    # string -- means we are not reading what we think we are.
    if not isinstance(rows, list):
        raise _bad_gateway()

    return [_validated_conversation(row) for row in rows]


@router.get(
    "/usage",
    response_model=UsageSummary,
    summary="How much of today's copilot allowance is left",
    responses={503: {"description": "The allowance could not be determined"}},
)
def get_usage(
    ctx: Annotated[SupabaseContext, Depends(get_supabase)],
) -> UsageSummary:
    """Story 9: show the daily allowance before the user types.

    Counts `ai_calls` rows with `kind='ask'` since midnight UTC, and only those.
    Extraction writes rows to the same table but does not consume this
    allowance, so an afternoon of pasting job descriptions leaves all twenty
    questions available. The filter that makes that true lives in
    app/quota.py's ask_count_params and is asserted there.

    Free, like /conversations: a count is a read, so checking the allowance
    never spends any of it.

    A count that cannot be established is a 503, never a zero. quota.py raises
    QuotaUnavailable for a failed, missing or unreadable count rather than
    returning 0, and this reports that honestly instead of telling the user
    they have twenty questions left when we have no idea. The detail names
    neither the database nor the provider.

    No ownership filter is sent: the SELECT policy on ai_calls scopes the count
    to the caller through the forwarded token.
    """
    now = current_utc_time()

    try:
        used = count_ask_calls_today(ctx, now)
    except QuotaUnavailable:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Usage is temporarily unavailable. Please try again.",
        ) from None

    return build_usage_summary(used, now)


# ===========================================================================
# POST /api/ai/extract  (story 6)
# ===========================================================================
def _record_attempt(
    ctx: SupabaseContext,
    *,
    kind: str,
    prompt_chars: int,
    ok: bool,
    error: str | None,
) -> bool:
    """Append the ai_calls audit row, and report whether it landed.

    Called AFTER the provider call, always, success or failure: a failed call
    still spent provider quota and still belongs in the audit trail. It cannot
    be written before -- ai_calls.ok is NOT NULL and the table grants no UPDATE,
    so a row cannot be reserved and completed later. The consequence is the
    documented one: concurrent requests can all pass the pre-check, so the daily
    cap is a courtesy limit against sequential use rather than a security
    control.

    A failed insert is swallowed here, not raised. The provider call is already
    paid for, and refusing to answer because our own audit write failed would
    punish the user for our database problem. quota.py has already logged it
    with a sanitised code. The cost is an under-count bounded by how often that
    insert fails, and the caller is told whether it happened so the usage figure
    it reports stays truthful.
    """
    try:
        record_ai_call(
            ctx, kind=kind, prompt_chars=prompt_chars, ok=ok, error=error
        )
    except QuotaUnavailable:
        return False
    return True


@router.post(
    "/extract",
    response_model=ExtractResponse,
    summary="Read a pasted job description into reviewable fields",
)
def extract_fields(
    body: ExtractRequest,
    ctx: Annotated[SupabaseContext, Depends(get_supabase)],
) -> ExtractResponse:
    """Story 6: turn a pasted posting into fields the user confirms.

    THIS ENDPOINT WRITES NO APPLICATION. It returns candidate values and
    nothing else; POST /api/applications is what stores them, once the user has
    read them. That ordering is the design, not an implementation detail: a
    model's reading of a stranger's job posting cannot become a row in the
    user's tracker without a human saying so.

    It never answers 5xx either. Every failure -- provider down, quota spent,
    output blocked, output unparseable, output failing validation -- comes back
    200 with ``ok=false``, empty fields and a sentence telling the user to type
    the form. Extraction has a working manual path, so degrading to it beats
    erroring, and a reviewer clicking this with a dead API key still sees a
    usable app.

    The pasted text is untrusted third-party content. It reaches the model
    exactly once, here, fenced and labelled as data, with output constrained to
    four short strings by EXTRACTION_RESPONSE_SCHEMA. The worst an injected
    instruction achieves is attacker text in a form field the user is reading
    before they save it. It never enters a copilot prompt.

    Does NOT consume the daily ask allowance: the ai_calls row is written with
    kind='extract', and quota.py counts only kind='ask'. It does spend the
    shared provider quota, which is the accepted gap recorded in quota.py's
    module docstring -- there is no per-user extraction ceiling in this version.
    """
    prompt = build_extraction_prompt(body.source_text)

    fields = ExtractedFields()
    extracted: dict | None = None
    ok = False
    message: str | None = None
    error: str | None = None

    try:
        text = generate_content(
            prompt,
            client=get_gemini_client(),
            response_schema=EXTRACTION_RESPONSE_SCHEMA,
        )
    except GeminiQuotaExceeded as err:
        error, message = err.code, EXTRACT_QUOTA_MESSAGE
    except GeminiError as err:
        # Covers unavailable, misconfigured, blocked and malformed alike. The
        # code is ours and already sanitised; the provider's body never reaches
        # here, so nothing in `error` can carry its prose.
        error, message = err.code, EXTRACT_UNAVAILABLE_MESSAGE
    else:
        try:
            payload = json.loads(text)
        except ValueError:
            error, message = "unparseable_json", EXTRACT_UNAVAILABLE_MESSAGE
        else:
            if not isinstance(payload, dict):
                error, message = "not_an_object", EXTRACT_UNAVAILABLE_MESSAGE
            else:
                try:
                    fields = ExtractedFields.model_validate(payload)
                except ValidationError:
                    # Rejected whole, never salvaged. Half-filling the form from
                    # a payload the contract refused would present unverified
                    # model output as though it had been checked.
                    fields = ExtractedFields()
                    error, message = "invalid_fields", EXTRACT_UNAVAILABLE_MESSAGE
                else:
                    ok = True
                    # The receipt is the raw payload, not the validated model:
                    # it records what the model actually returned, including a
                    # key we did not expect.
                    extracted = payload

    _record_attempt(
        ctx, kind="extract", prompt_chars=len(prompt), ok=ok, error=error
    )

    return ExtractResponse(
        ok=ok, fields=fields, extracted=extracted, message=message
    )


# ===========================================================================
# POST /api/ai/ask  (stories 7 and 9)
# ===========================================================================
@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a question about the caller's own applications",
    responses={
        429: {"description": "Today's allowance is spent, or the provider's is"},
        503: {"description": "The AI or the database is unavailable"},
    },
)
def ask_copilot(
    body: AskRequest,
    ctx: Annotated[SupabaseContext, Depends(get_supabase)],
) -> AskResponse:
    """Story 7: answer a question grounded only in the caller's own rows.

    The order of operations is the security story, so it is worth reading in
    order:

    1. The allowance is checked BEFORE anything else. Over the limit is a 429
       and Gemini is never called -- the cheapest request is the one never made.
       A count that cannot be read is a 503, never a zero.
    2. Grounding rows are fetched with the caller's own token, so row-level
       security scopes them. No ownership filter is sent.
    3. The prompt is built from the allow-listed fields only. source_text and
       extracted are excluded twice over: the SELECT cannot ask for them and
       the builder cannot render them.
    4. The model is called. Its output is TEXT and nothing else: it triggers no
       write, no status change and no endpoint call. That is the decisive
       defence against anything injected through a user's own notes, and it is
       why the answer is display-only.
    5. The attempt is recorded, then the exchange is persisted.

    The answer can never modify an application. There is no code path from this
    handler to the applications table except the read in step 2.
    """
    now = current_utc_time()

    # 1. Allowance, before any provider call.
    try:
        allowance = require_ask_allowance(ctx, now)
    except QuotaExhausted as err:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"You have used all {err.summary.limit} copilot questions for "
                "today. They reset at midnight UTC."
            ),
        ) from None
    except QuotaUnavailable:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The copilot is temporarily unavailable. Please try again.",
        ) from None

    # 2. Grounding rows, scoped by RLS.
    try:
        rows = ctx.request(
            "GET",
            APPLICATIONS_TABLE_PATH,
            params={
                "select": GROUNDING_SELECT_COLUMNS,
                "order": GROUNDING_ORDER,
                "limit": str(GROUNDING_FETCH_LIMIT),
            },
        )
    except SupabaseRestError as err:
        raise http_error_for(err) from None

    if not isinstance(rows, list):
        raise _bad_gateway()

    # 3. Prompt. Rows are passed through unvalidated on purpose: every value is
    # sanitised and length-capped by the builder, and a missing or null field
    # renders empty rather than raising, so an odd row cannot break the prompt
    # or produce a 502 for a question we could still have answered.
    built = build_copilot_prompt(body.question, rows)

    # 4. The provider.
    try:
        answer = generate_content(built.prompt, client=get_gemini_client())
    except GeminiError as err:
        _record_attempt(
            ctx, kind="ask", prompt_chars=len(built.prompt), ok=False,
            error=err.code,
        )
        raise _ask_failure(err) from None

    recorded = _record_attempt(
        ctx, kind="ask", prompt_chars=len(built.prompt), ok=True, error=None
    )

    # 5. Persist the exchange. `return=representation` is required here, unlike
    # the ai_calls insert: the response carries the server-assigned id and
    # created_at so the client can append to its history without a second
    # request.
    conversation = _persist_conversation(ctx, body.question, answer)

    return AskResponse(
        id=conversation.id,
        created_at=conversation.created_at,
        answer=conversation.answer,
        grounded_rows=built.grounded_rows,
        truncated=built.truncated,
        # Derived rather than re-counted: one row was just added, so a second
        # count query would cost a round trip to learn what we already know.
        # If the audit insert failed, the figure is not incremented, so what
        # the user is told matches what the table holds.
        usage=build_usage_summary(
            allowance.used + (1 if recorded else 0), now
        ),
    )


def _ask_failure(err: GeminiError) -> HTTPException:
    """Map a provider failure to a status a client can act on.

    Three outcomes, because a user can do three different things:

    * 429 -- the provider is out of quota for everyone. Distinct from our own
      per-user 429, and worded so the two are distinguishable without naming
      the provider.
    * 422 -- the model declined to answer. Not a server failure: the question
      or the surrounding rows tripped a safety filter, and rephrasing may
      work. Reported as the request's problem rather than ours, because
      answering 503 would invite a retry that fails identically.
    * 503 -- everything else: unavailable, misconfigured, malformed output.

    No branch names the provider, echoes its body, or reveals its status code.
    """
    if isinstance(err, GeminiQuotaExceeded):
        return HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                "The AI service is at its daily limit. Please try again "
                "tomorrow."
            ),
        )
    if isinstance(err, GeminiBlocked):
        return HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The AI declined to answer that. Try rephrasing it.",
        )
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="The copilot is temporarily unavailable. Please try again.",
    )


def _persist_conversation(
    ctx: SupabaseContext, question: str, answer: str
) -> ConversationOut:
    """Store one exchange and return it as the database recorded it.

    No user_id in the payload: the column default supplies auth.uid() from the
    verified token, and the INSERT policy's WITH CHECK is the backstop.

    A failure here is a 503 even though the model has already answered, which
    is a real trade-off and the honest side of it. Returning the answer with no
    id would leave the client's history and the server's disagreeing about an
    exchange that happened; the ai_calls row is already written either way, so
    the allowance stays accurate and the user can retry.
    """
    try:
        created = ctx.request(
            "POST",
            CONVERSATIONS_TABLE_PATH,
            params={"select": CONVERSATION_SELECT_COLUMNS},
            json={"question": question, "answer": answer},
            prefer="return=representation",
        )
    except SupabaseRestError as err:
        raise http_error_for(err) from None

    # PostgREST returns a representation as a single-element array even for one
    # object. Exactly one, insisted on for the same reason the applications
    # router does: an empty array would mean the insert produced no row, and
    # more than one that something other than our single-object insert ran.
    if not isinstance(created, list) or len(created) != 1:
        raise _bad_gateway()

    return _validated_conversation(created[0])
