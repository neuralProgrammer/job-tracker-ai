"""Create and list applications (stories 2, 3 and 8).

Two endpoints, and a short list of things neither of them does.

Neither filters by user. There is no `WHERE user_id = ...` in this file and
there must never be one: row-level security in 002_rls.sql is the single
tenancy boundary, and an application-level filter would be a second one, free
to drift, that would mask a policy regression by returning the right answer for
the wrong reason. The list endpoint sees only the caller's rows because the
SELECT policy says so; the create endpoint cannot write someone else's row
because the column default supplies auth.uid() and the INSERT policy's
WITH CHECK rejects anything else.

Neither sends `user_id`. See ApplicationCreate.to_insert_payload.

Neither trusts what comes back. PostgREST responses are validated against
ApplicationOut here rather than being handed to FastAPI's response_model, for
a specific reason explained at _validated_row.

The single-row operations added in component 4a (GET and DELETE by id) hold to
all of that, and add one rule of their own: an EMPTY ARRAY is the only thing
that means "no such application". See _single_row_request.
"""

from typing import Annotated, Any, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response, status
from pydantic import ValidationError

from app.auth import get_current_user_id
from app.db import SupabaseContext, SupabaseRestError, get_supabase, http_error_for
from app.schemas import (
    ApplicationCreate,
    ApplicationOut,
    ApplicationStatus,
    ApplicationUpdate,
)

# The PostgREST table this router owns.
TABLE_PATH = "/applications"

# The columns requested from PostgREST, derived from the response model rather
# than written out again. The two therefore cannot drift: a field added to
# ApplicationOut is fetched, one removed stops crossing the network, and
# source_text and extracted are excluded in both places by construction rather
# than by two lists that agree today.
SELECT_COLUMNS = ",".join(ApplicationOut.model_fields)

# Story 8: stale applications must be visible, so the newest-touched row comes
# first. updated_at is maintained by the BEFORE UPDATE trigger, not by the
# client, so this ordering cannot be gamed.
DEFAULT_ORDER = "updated_at.desc"

# Authentication lives on the router, never on FastAPI() and never as
# middleware, so /health cannot acquire an auth requirement by accident --
# the invariant tests/test_health.py pins.
#
# get_supabase already depends on get_current_user_id, so this is
# belt-and-braces: a route added to this router later that forgets to take the
# context is still protected. FastAPI caches a dependency per request, so it
# resolves once rather than twice.
router = APIRouter(
    prefix="/api/applications",
    tags=["applications"],
    dependencies=[Depends(get_current_user_id)],
)


def _validated_row(row: object) -> ApplicationOut:
    """Validate one row from PostgREST, or fail as a 502.

    Why validate here instead of declaring response_model and letting FastAPI
    do it: FastAPI's response validation runs AFTER the handler returns, and a
    row that fails it raises ResponseValidationError, which surfaces as a 500
    with no handling and a stack trace in the logs. A malformed upstream
    response is not an internal error in this service -- it means the database
    returned something we cannot interpret, which is exactly what 502 means.

    So the shape is checked while we can still choose the status code, and the
    ValidationError's detail is discarded: it would quote the offending values,
    which are row contents.
    """
    try:
        return ApplicationOut.model_validate(row)
    except ValidationError:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Database error",
        ) from None


@router.get(
    "",
    response_model=list[ApplicationOut],
    summary="List the caller's applications",
)
def list_applications(
    ctx: Annotated[SupabaseContext, Depends(get_supabase)],
    application_status: Annotated[
        Optional[ApplicationStatus],
        Query(
            alias="status",
            description="Return only applications with this status.",
        ),
    ] = None,
) -> list[ApplicationOut]:
    """Stories 3 and 8: every application of the caller's, newest touched first.

    Deliberately unpaginated, per SPEC.md section 3: a job seeker has tens of
    rows and the (user_id, status) index covers the access pattern.

    The status filter is typed as the Literal, so an unrecognised value is a 422
    raised during request parsing -- before any outbound request exists. The
    filter itself goes into `params`, never concatenated into the path: httpx
    URL-encodes the values, and PostgREST reads its filters from the query
    string, which is what would make interpolation a way to inject filter
    syntax. The `eq.` prefix is part of the value, and the value can only be one
    of five constants.
    """
    params: dict[str, str] = {"select": SELECT_COLUMNS, "order": DEFAULT_ORDER}
    if application_status is not None:
        params["status"] = f"eq.{application_status}"

    try:
        rows = ctx.request("GET", TABLE_PATH, params=params)
    except SupabaseRestError as err:
        raise http_error_for(err) from None

    # A list endpoint must get a list. Anything else -- an object, a null, a
    # string -- means we are not reading what we think we are.
    if not isinstance(rows, list):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Database error",
        )

    return [_validated_row(row) for row in rows]


@router.post(
    "",
    response_model=ApplicationOut,
    status_code=status.HTTP_201_CREATED,
    summary="Create an application",
)
def create_application(
    body: ApplicationCreate,
    ctx: Annotated[SupabaseContext, Depends(get_supabase)],
) -> ApplicationOut:
    """Story 2: add an application.

    `Prefer: return=representation` asks PostgREST for the stored row, so the
    response carries the server-assigned id, the defaulted status and both
    timestamps without a second round trip. `select=` is sent on the write too,
    so the representation excludes source_text and extracted rather than
    fetching them and discarding them here.

    PostgREST returns that representation as a single-element ARRAY, not an
    object -- it returns all JSON results in an array even when there is one
    item. The unwrapping below is that, and it insists on exactly one element:
    an empty array would mean the insert produced no row, and more than one
    would mean something other than our single-object insert ran. Neither is
    something to paper over by taking the first element and hoping.
    """
    try:
        created = ctx.request(
            "POST",
            TABLE_PATH,
            params={"select": SELECT_COLUMNS},
            json=body.to_insert_payload(),
            prefer="return=representation",
        )
    except SupabaseRestError as err:
        raise http_error_for(err) from None

    if not isinstance(created, list) or len(created) != 1:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Database error",
        )

    return _validated_row(created[0])


# --- single-row operations (component 4a) ---------------------------------


def _not_found() -> HTTPException:
    """404 for a row that does not exist OR is not the caller's.

    One response for both cases, deliberately. Row-level security makes
    another user's row invisible to the SELECT policy and unmatched by the
    DELETE policy's USING clause, so from here the two are indistinguishable --
    and they must stay that way. A 403 for "exists but is not yours" would turn
    this endpoint into an oracle for which application ids exist, which is a
    disclosure the ids being unguessable UUIDs is meant to prevent.

    The detail carries no id, no owner and no hint about which case it was.
    """
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Application not found",
    )


def _bad_gateway() -> HTTPException:
    """502 for an upstream answer we cannot interpret.

    Same detail string as _validated_row and the create handler, so a client
    cannot tell which internal check rejected the response.
    """
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail="Database error",
    )


def _single_row_request(
    ctx: SupabaseContext,
    method: str,
    application_id: UUID,
    *,
    json: Optional[Any] = None,
    prefer: Optional[str] = None,
) -> object:
    """Address exactly one row by id, and return the single element returned.

    Shared by GET and DELETE so the filter and the interpretation rules exist
    in one place rather than twice.

    `id=eq.<uuid>` is not a convenience, it is a safety boundary. PostgREST
    does not require a filter on a write: a DELETE without one removes every
    row the policy permits, which here means every application the caller
    owns. RLS would not help -- it scopes to the user, not to the row. The
    filter is therefore built here, once, from the path parameter, and passed
    through `params` so httpx encodes it rather than it being concatenated
    into the path.

    Interpretation, and the one thing this component had to get right:

      * SupabaseRestError  -> http_error_for unchanged (503 transport, 502
        otherwise). NO status is special-cased, and upstream HTTP 404 in
        particular is NOT treated as a missing application. Every PostgREST
        error code that returns 404 is a path or schema fault -- PGRST125
        invalid path, PGRST202 function not found, PGRST205 table not found --
        and PostgREST documents no error code at all for "no rows matched" on
        an ordinary array-returning request. Mapping those to 404 would report
        a dropped table or a stale schema cache as "application not found",
        which is the most misleading answer available: the API would look like
        it was working.
      * not a list (including None, which is what an empty body becomes)
        -> 502. We asked for an array; anything else means we are not talking
        to the API we think we are.
      * []        -> 404. The ONLY path to a 404. An empty array is what RLS
        produces for a row the caller cannot see: no rows match, so no error
        is raised and the result is empty.
      * len > 1   -> 502. Impossible against a primary key, so if it happens
        the premise is wrong and guessing would be worse than failing.
      * [element] -> returned to the caller of this function.

    The element is returned unvalidated; what each endpoint does with it
    differs, so that choice belongs to them.

    `json` exists for PATCH, which is the only single-row operation carrying a
    body. It defaults to None, which is what GET and DELETE pass and what
    db.py sends as no body at all -- so adding it left component 4a's two
    verbs byte-identical on the wire, and the tests asserting their outbound
    body is None are what hold that true.
    """
    params = {"select": SELECT_COLUMNS, "id": f"eq.{application_id}"}

    try:
        body = ctx.request(method, TABLE_PATH, params=params, json=json, prefer=prefer)
    except SupabaseRestError as err:
        raise http_error_for(err) from None

    if not isinstance(body, list):
        raise _bad_gateway()
    if not body:
        raise _not_found()
    if len(body) != 1:
        raise _bad_gateway()

    return body[0]


@router.get(
    "/{application_id}",
    response_model=ApplicationOut,
    summary="Get one of the caller's applications",
    responses={404: {"description": "No such application, or not the caller's"}},
)
def get_application(
    ctx: Annotated[SupabaseContext, Depends(get_supabase)],
    application_id: Annotated[
        UUID, Path(description="The application's id.")
    ],
) -> ApplicationOut:
    """Story 3: read a single application.

    The path parameter is typed UUID, so a malformed id is a 422 raised while
    FastAPI parses the request -- before the handler runs and therefore before
    any outbound request exists. That is cheaper than a round trip and it keeps
    a junk id from ever reaching a query string.

    No ownership filter is sent. The SELECT policy in 002_rls.sql
    (`using (auth.uid() = user_id)`) is what makes another user's row return as
    an empty array, which this turns into a 404.
    """
    row = _single_row_request(ctx, "GET", application_id)
    return _validated_row(row)


@router.delete(
    "/{application_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    summary="Delete one of the caller's applications",
    responses={
        204: {"description": "Deleted."},
        404: {"description": "No such application, or not the caller's"},
    },
)
def delete_application(
    ctx: Annotated[SupabaseContext, Depends(get_supabase)],
    application_id: Annotated[
        UUID, Path(description="The application's id.")
    ],
) -> Response:
    """Story 5: delete an application.

    `Prefer: return=representation` is what makes an honest answer possible,
    and it is required rather than decorative. db.py returns the parsed body
    and never the response headers, so PostgREST's Content-Range -- its
    affected-row count -- is not available to us. Without the representation a
    delete that matched nothing is indistinguishable from one that removed a
    row, and we would answer 204 for another user's application: a lie about
    data we never touched.

    So deletion is confirmed by exactly one returned row, and nothing else
    counts. An empty body (None, which is also what a 204 from upstream looks
    like here) is NOT success -- it means the preference was not honoured and
    the outcome is unknown, so it is a 502. Answering 204 there would claim a
    deletion we cannot verify, and 404 would deny one that may have happened.

    `select=` is sent on the delete too, so the representation we immediately
    discard excludes source_text and extracted rather than shipping a whole
    pasted job description across the Tokyo hop to be thrown away.

    The row is discarded once counted: the caller asked for the record to be
    gone, and returning its contents would be an odd parting gift. 204 with an
    empty body says exactly what happened and nothing more.
    """
    _single_row_request(
        ctx,
        "DELETE",
        application_id,
        prefer="return=representation",
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.patch(
    "/{application_id}",
    response_model=ApplicationOut,
    summary="Update some of the fields of one of the caller's applications",
    responses={404: {"description": "No such application, or not the caller's"}},
)
def patch_application(
    body: ApplicationUpdate,
    ctx: Annotated[SupabaseContext, Depends(get_supabase)],
    application_id: Annotated[UUID, Path(description="The application's id.")],
) -> ApplicationOut:
    """Story 4: change an application's fields, including its status.

    PATCH rather than PUT, per SPEC.md section 3: a status change is a partial
    update, and a dedicated /status endpoint would be ceremony without a
    history table.

    What reaches the database is only what the client supplied -- see
    ApplicationUpdate.to_update_payload. Omitted fields are absent from the
    body and PostgREST leaves those columns alone; that premise was verified
    against the live project rather than assumed, with a PATCH carrying only
    `status` leaving company, role and notes intact. An explicit null is sent
    AS null, so clearing a nullable field works; the three NOT NULL columns
    have already been refused a null by the model.

    `Prefer: return=representation` returns the stored row, so the response
    carries the new `updated_at` the BEFORE UPDATE trigger set -- which is what
    story 8 reads -- without a second round trip. One consequence worth
    knowing: the trigger fires even when the new values equal the old ones, so
    a PATCH that changes nothing still moves the row to the top of the list.
    That is the database's behaviour and matches "when I last touched it".

    No ownership filter is sent. The UPDATE policy in 002_rls.sql carries
    `using (auth.uid() = user_id)`, which leaves another user's row unmatched,
    and `with check (auth.uid() = user_id)`, which is what would reject an
    attempt to reassign a row to someone else. Since this model has no
    user_id field, that second half has nothing to catch here -- it is the
    backstop, not the gate.

    There is no optimistic concurrency: two simultaneous PATCHes are
    last-write-wins. Correct for a single-user tracker, wrong for a
    multi-writer system, and recorded rather than built.
    """
    row = _single_row_request(
        ctx,
        "PATCH",
        application_id,
        json=body.to_update_payload(),
        prefer="return=representation",
    )
    return _validated_row(row)
