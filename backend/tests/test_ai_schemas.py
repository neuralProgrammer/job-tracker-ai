"""Tests for the AI request/response schemas.

Entirely offline: these models touch nothing but their own input.
"""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.ai_schemas import (
    EXTRACTION_RESPONSE_SCHEMA,
    MAX_QUESTION_CHARS,
    MAX_SHORT_FIELD_CHARS,
    MAX_SOURCE_TEXT_CHARS,
    MIN_SOURCE_TEXT_CHARS,
    AskRequest,
    AskResponse,
    ExtractedFields,
    ExtractRequest,
    ExtractResponse,
    UsageSummary,
)

VALID_POSTING = "Backend engineer wanted at a small company in Pune. " * 3


# ---------------------------------------------------------------------------
# ExtractedFields: normalisation
# ---------------------------------------------------------------------------
def test_extracted_fields_strip_surrounding_whitespace():
    fields = ExtractedFields(company="  Acme Corp  ", role="\tBackend Engineer\n")

    assert fields.company == "Acme Corp"
    assert fields.role == "Backend Engineer"


@pytest.mark.parametrize("blank", ["", "   ", "\t", "\n  \n"])
def test_extracted_fields_turn_blank_strings_into_none(blank: str):
    fields = ExtractedFields(company=blank, role=blank, location=blank, job_url=blank)

    assert fields.company is None
    assert fields.role is None
    assert fields.location is None
    assert fields.job_url is None


def test_extracted_fields_allow_everything_missing():
    """A posting the model could not read yields nulls, not an error."""
    fields = ExtractedFields()

    assert fields.model_dump() == {
        "company": None,
        "role": None,
        "location": None,
        "job_url": None,
    }


def test_extracted_fields_reject_over_long_values():
    with pytest.raises(ValidationError):
        ExtractedFields(company="x" * (MAX_SHORT_FIELD_CHARS + 1))


def test_extracted_fields_measure_length_after_stripping():
    """Padding must not count towards the cap."""
    padded = "  " + "x" * MAX_SHORT_FIELD_CHARS + "  "

    assert ExtractedFields(company=padded).company == "x" * MAX_SHORT_FIELD_CHARS


# ---------------------------------------------------------------------------
# ExtractedFields: job_url scheme
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "url",
    [
        "https://jobs.example.com/posting/1",
        "http://jobs.example.com/posting/1",
        "HTTPS://JOBS.EXAMPLE.COM/x",
    ],
)
def test_job_url_accepts_absolute_http_urls(url: str):
    assert ExtractedFields(job_url=url).job_url == url


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "file:///etc/passwd",
        "ftp://example.com/jobs",
        "/relative/path",
        "jobs.example.com/posting",
        "https://",
    ],
)
def test_job_url_rejects_anything_but_absolute_http(url: str):
    with pytest.raises(ValidationError):
        ExtractedFields(job_url=url)


# ---------------------------------------------------------------------------
# ExtractedFields: malformed model output is rejected whole
# ---------------------------------------------------------------------------
def test_extracted_fields_reject_unknown_keys():
    """A model that invents a key fails loudly instead of having it dropped."""
    with pytest.raises(ValidationError):
        ExtractedFields(company="Acme", salary="90000")


@pytest.mark.parametrize("bad", [12345, 3.5, True, {"a": 1}, ["Acme"]])
def test_extracted_fields_do_not_coerce_non_strings(bad: object):
    """No silent stringification: a number never becomes a company name."""
    with pytest.raises(ValidationError):
        ExtractedFields(company=bad)


def test_one_invalid_field_rejects_the_whole_payload():
    """Partial acceptance would show unverified model output as verified."""
    with pytest.raises(ValidationError):
        ExtractedFields(company="Acme Corp", job_url="javascript:alert(1)")


# ---------------------------------------------------------------------------
# ExtractRequest
# ---------------------------------------------------------------------------
def test_extract_request_accepts_a_normal_posting():
    assert ExtractRequest(source_text=VALID_POSTING).source_text.startswith("Backend")


def test_extract_request_strips_before_measuring_minimum():
    with pytest.raises(ValidationError):
        ExtractRequest(source_text="   " + "x" * (MIN_SOURCE_TEXT_CHARS - 1) + "   ")


def test_extract_request_rejects_an_over_long_paste():
    with pytest.raises(ValidationError):
        ExtractRequest(source_text="x" * (MAX_SOURCE_TEXT_CHARS + 1))


def test_extract_request_rejects_unknown_keys():
    with pytest.raises(ValidationError):
        ExtractRequest(source_text=VALID_POSTING, user_id="someone-else")


# ---------------------------------------------------------------------------
# AskRequest
# ---------------------------------------------------------------------------
def test_ask_request_strips_the_question():
    assert AskRequest(question="  how many offers?  ").question == "how many offers?"


@pytest.mark.parametrize("blank", ["", "   ", "\n\t "])
def test_ask_request_rejects_whitespace_only_questions(blank: str):
    with pytest.raises(ValidationError):
        AskRequest(question=blank)


def test_ask_request_rejects_an_over_long_question():
    with pytest.raises(ValidationError):
        AskRequest(question="x" * (MAX_QUESTION_CHARS + 1))


def test_ask_request_rejects_unknown_keys():
    with pytest.raises(ValidationError):
        AskRequest(question="how many offers?", user_id="someone-else")


# ---------------------------------------------------------------------------
# Response contracts
# ---------------------------------------------------------------------------
def test_extract_response_carries_the_degraded_shape():
    response = ExtractResponse(
        ok=False,
        fields=ExtractedFields(),
        message="The AI is unavailable. Fill the form manually.",
    )

    assert response.ok is False
    assert response.extracted is None
    assert response.fields.company is None


def test_ask_response_carries_grounding_and_usage_metadata():
    response = AskResponse(
        id=uuid4(),
        created_at=datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc),
        answer="You have two applications at interview stage.",
        grounded_rows=2,
        truncated=False,
        usage=UsageSummary(
            limit=20,
            used=3,
            remaining=17,
            resets_at=datetime(2026, 12, 11, tzinfo=timezone.utc),
        ),
    )

    assert response.usage.remaining == 17
    assert response.truncated is False


# ---------------------------------------------------------------------------
# The Gemini response schema must not drift from the model
# ---------------------------------------------------------------------------
def test_gemini_schema_properties_match_the_extraction_model():
    assert set(EXTRACTION_RESPONSE_SCHEMA["properties"]) == set(
        ExtractedFields.model_fields
    )
    assert set(EXTRACTION_RESPONSE_SCHEMA["required"]) == set(
        ExtractedFields.model_fields
    )


def test_gemini_schema_asks_for_plain_required_strings():
    """Empty string, not null, is how "not stated" comes back.

    Keeps the schema inside the simplest supported shape; _blank_to_none turns
    the empty string into None on the way in.
    """
    for spec in EXTRACTION_RESPONSE_SCHEMA["properties"].values():
        assert spec == {"type": "string"}
    assert EXTRACTION_RESPONSE_SCHEMA["type"] == "object"
