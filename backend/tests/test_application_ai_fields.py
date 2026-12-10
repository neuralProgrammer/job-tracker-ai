"""ApplicationCreate's source_text and extracted fields (P3 component 4).

Three things are being pinned here, and the third is the one that matters most:

  * create ACCEPTS both fields, bounded;
  * update REFUSES both, and out NEVER RETURNS them;
  * extraction does not save -- which is a property of the API's shape, not of
    any one handler, so it is asserted as "the only route that can store these
    is the one the user confirms through".

A separate file from test_applications.py on purpose: that file has 342 passing
tests and none of them should move for a field addition.
"""

from __future__ import annotations

import json
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import app
from app.routers.applications import SELECT_COLUMNS
from app.schemas import (
    EXTRACTED_MAX_SERIALIZED_LENGTH,
    SOURCE_TEXT_MAX_LENGTH,
    ApplicationCreate,
    ApplicationOut,
    ApplicationUpdate,
)

PATH = "/api/applications"

client = TestClient(app, raise_server_exceptions=False)

POSTING = "We are hiring a Backend Engineer in Pune. " * 20
RECEIPT = {
    "company": "Fake Co",
    "role": "Backend Engineer",
    "location": "Pune",
    "job_url": "",
}


def _row(**overrides) -> dict:
    row = {
        "id": str(uuid4()),
        "company": "Fake Co",
        "role": "Backend Engineer",
        "location": "Pune",
        "job_url": None,
        "notes": None,
        "status": "saved",
        "created_at": "2026-12-01T10:00:00+00:00",
        "updated_at": "2026-12-01T10:00:00+00:00",
    }
    row.update(overrides)
    return row


def _post(token: str, body: dict):
    return client.post(PATH, headers={"Authorization": f"Bearer {token}"}, json=body)


def _body(**overrides) -> dict:
    body = {"company": "Fake Co", "role": "Backend Engineer"}
    body.update(overrides)
    return body


# ---------------------------------------------------------------------------
# Create accepts both fields
# ---------------------------------------------------------------------------
def test_create_accepts_source_text_and_extracted():
    model = ApplicationCreate(
        company="Fake Co", role="Backend Engineer",
        source_text=POSTING, extracted=RECEIPT,
    )

    assert model.source_text == POSTING
    assert model.extracted == RECEIPT


def test_both_fields_remain_optional():
    """A manually typed application sends neither, and must still work."""
    model = ApplicationCreate(company="Fake Co", role="Backend Engineer")

    assert model.source_text is None
    assert model.extracted is None
    payload = model.to_insert_payload()
    assert "source_text" not in payload
    assert "extracted" not in payload


def test_source_text_is_stored_verbatim():
    """A pasted posting is the user's text: no stripping, no normalisation."""
    padded = "  leading and trailing whitespace is preserved  \n"

    model = ApplicationCreate(
        company="Fake Co", role="Backend Engineer", source_text=padded
    )

    assert model.source_text == padded


def test_both_fields_reach_the_insert_payload():
    payload = ApplicationCreate(
        company="Fake Co", role="Backend Engineer",
        source_text=POSTING, extracted=RECEIPT,
    ).to_insert_payload()

    assert payload["source_text"] == POSTING
    assert payload["extracted"] == RECEIPT


def test_the_insert_payload_still_carries_no_user_id():
    payload = ApplicationCreate(
        company="Fake Co", role="Backend Engineer",
        source_text=POSTING, extracted=RECEIPT,
    ).to_insert_payload()

    assert "user_id" not in payload


def test_an_explicit_null_is_dropped_so_the_column_default_applies():
    payload = ApplicationCreate.model_validate(
        {"company": "Fake Co", "role": "Backend Engineer",
         "source_text": None, "extracted": None}
    ).to_insert_payload()

    assert "source_text" not in payload
    assert "extracted" not in payload


# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------
def test_source_text_is_bounded():
    with pytest.raises(ValidationError):
        ApplicationCreate(
            company="Fake Co", role="Backend Engineer",
            source_text="x" * (SOURCE_TEXT_MAX_LENGTH + 1),
        )


def test_source_text_bound_matches_what_extraction_accepts():
    """The same text must not be accepted by /extract and refused on save."""
    from app.ai_schemas import MAX_SOURCE_TEXT_CHARS

    assert SOURCE_TEXT_MAX_LENGTH == MAX_SOURCE_TEXT_CHARS


def test_source_text_at_exactly_the_limit_is_accepted():
    model = ApplicationCreate(
        company="Fake Co", role="Backend Engineer",
        source_text="x" * SOURCE_TEXT_MAX_LENGTH,
    )

    assert len(model.source_text) == SOURCE_TEXT_MAX_LENGTH


def test_an_oversized_receipt_is_refused():
    """Unbounded jsonb from a client is free storage exhaustion."""
    huge = {"company": "x" * (EXTRACTED_MAX_SERIALIZED_LENGTH + 100)}

    with pytest.raises(ValidationError):
        ApplicationCreate(
            company="Fake Co", role="Backend Engineer", extracted=huge
        )


def test_a_receipt_just_inside_the_limit_is_accepted():
    value = {"company": "x" * (EXTRACTED_MAX_SERIALIZED_LENGTH - 50)}
    assert len(json.dumps(value, separators=(",", ":"))) <= EXTRACTED_MAX_SERIALIZED_LENGTH

    model = ApplicationCreate(
        company="Fake Co", role="Backend Engineer", extracted=value
    )

    assert model.extracted == value


@pytest.mark.parametrize("bad", ["a string", 42, [1, 2, 3], True])
def test_extracted_must_be_a_json_object(bad: object):
    with pytest.raises(ValidationError):
        ApplicationCreate(
            company="Fake Co", role="Backend Engineer", extracted=bad
        )


def test_an_unexpected_key_in_the_receipt_is_kept():
    """It is a receipt of what the model returned, not a second schema.

    Constraining its shape would defeat the purpose: if the model emits a key
    we did not expect, the record should say so.
    """
    model = ApplicationCreate(
        company="Fake Co", role="Backend Engineer",
        extracted={"company": "Fake Co", "salary_guess": "90000"},
    )

    assert model.extracted["salary_guess"] == "90000"


# ---------------------------------------------------------------------------
# Update refuses both; Out returns neither
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("field", ["source_text", "extracted"])
def test_update_refuses_both_fields(field: str):
    """The receipt records what was extracted when the row was made."""
    with pytest.raises(ValidationError):
        ApplicationUpdate.model_validate({field: "anything"})


def test_update_still_accepts_an_ordinary_change():
    assert ApplicationUpdate(status="interview").to_update_payload() == {
        "status": "interview"
    }


@pytest.mark.parametrize("field", ["source_text", "extracted"])
def test_out_does_not_expose_either_field(field: str):
    assert field not in ApplicationOut.model_fields


@pytest.mark.parametrize("field", ["source_text", "extracted"])
def test_the_select_column_list_still_excludes_both(field: str):
    """SELECT_COLUMNS is derived from ApplicationOut, so this follows -- but a
    regression here would ship a whole pasted posting in every list row."""
    assert field not in SELECT_COLUMNS


def test_out_ignores_the_fields_even_if_a_row_carries_them():
    row = _row()
    row["source_text"] = POSTING
    row["extracted"] = RECEIPT

    out = ApplicationOut.model_validate(row)

    assert not hasattr(out, "source_text")
    assert "source_text" not in out.model_dump()
    assert "extracted" not in out.model_dump()


# ---------------------------------------------------------------------------
# End to end: the stored row comes back without the two fields
# ---------------------------------------------------------------------------
def test_create_with_extraction_output_returns_a_row_without_it(
    supabase_stub, make_token
):
    supabase_stub.rest_status = 201
    supabase_stub.rest_body = [_row()]

    response = _post(
        make_token(), _body(source_text=POSTING, extracted=RECEIPT)
    )

    assert response.status_code == 201
    assert "source_text" not in response.json()
    assert "extracted" not in response.json()


def test_the_outbound_insert_carries_both_fields(supabase_stub, make_token):
    supabase_stub.rest_status = 201
    supabase_stub.rest_body = [_row()]

    _post(make_token(), _body(source_text=POSTING, extracted=RECEIPT))

    sent = supabase_stub.rest_requests[-1]
    assert sent["method"] == "POST"
    assert sent["body"]["source_text"] == POSTING
    assert sent["body"]["extracted"] == RECEIPT
    assert "user_id" not in sent["body"]


def test_the_insert_still_selects_only_the_out_columns(supabase_stub, make_token):
    """So the representation we read back excludes the posting and the receipt."""
    supabase_stub.rest_status = 201
    supabase_stub.rest_body = [_row()]

    _post(make_token(), _body(source_text=POSTING, extracted=RECEIPT))

    from urllib.parse import parse_qs

    query = parse_qs(supabase_stub.rest_requests[-1]["query"])
    assert query["select"] == [SELECT_COLUMNS]


# Extraction-never-saves is asserted behaviourally in
# tests/test_ai_extract_ask.py::test_extract_writes_no_application, which checks
# the outbound database calls. An earlier version of that assertion lived here
# and walked app.routes looking for write methods under /api/ai; FastAPI nests
# included routers, so the filter matched nothing and the test passed vacuously
# -- it would have stayed green after POST /api/ai/extract was added. Removed
# rather than repaired: the behavioural test is the real guarantee.
