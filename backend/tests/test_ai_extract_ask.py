"""POST /api/ai/extract and POST /api/ai/ask (P3 components 6 and 7).

Offline. Two things are faked and nothing else:

* The Gemini wire, through httpx.MockTransport injected where the router asks
  for its client. The REAL generate_content runs -- prompt assembly, status
  mapping, response parsing, every error branch -- so these tests exercise the
  code that will run in production and only the socket is absent. No API key is
  used and no quota is spent.

* The Supabase context, through a scripted subclass. /ask makes four separate
  database calls (count, grounding read, audit insert, conversation insert) and
  the loopback stub in conftest.py serves one scripted answer to every REST
  request, so it cannot drive four different ones -- and teaching it to would
  mean editing a fixture 400 other tests depend on. The scripted context
  dispatches per path and records everything, which is what makes the
  order-of-operations assertions possible.

Authentication is tested through the real stub, because that path is real.

These tests prove NOTHING about row ownership: that is Postgres's job, covered
by the two-user behavioural test in SPEC.md section 2. What is in scope is
everything that has to be true for row-level security to do it -- no ownership
filter sent, no user_id written, and no column outside the grounding allow-list
ever requested.
"""

from __future__ import annotations

import json
from typing import Any, Callable
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from app.db import SupabaseContext, SupabaseRestError, get_supabase
from app.main import app
from app.prompts import GROUNDING_FIELDS, MAX_GROUNDED_ROWS
from app.quota import ASK_DAILY_LIMIT
from app.routers.ai import (
    GROUNDING_FETCH_LIMIT,
    GROUNDING_ORDER,
    GROUNDING_SELECT_COLUMNS,
)

EXTRACT_PATH = "/api/ai/extract"
ASK_PATH = "/api/ai/ask"

client = TestClient(app, raise_server_exceptions=False)

POSTING = (
    "Fake Co is hiring a Backend Engineer in Pune. You will work on APIs. "
    "Apply at https://jobs.example.com/be-1. " * 3
)
QUESTION = "Which of my applications are at interview stage?"

# Planted in fake provider bodies and in row fields that must never surface.
PROVIDER_PROSE = "PROVIDER_PROSE_MUST_NOT_LEAK_6b4e"
SOURCE_TEXT_SENTINEL = "SOURCE_TEXT_MUST_NOT_REACH_A_PROMPT_1d9f"
EXTRACTED_SENTINEL = "EXTRACTED_MUST_NOT_REACH_A_PROMPT_7c2a"

Handler = Callable[[httpx.Request], httpx.Response]


# ---------------------------------------------------------------------------
# Gemini, faked at the wire
# ---------------------------------------------------------------------------
@pytest.fixture
def gemini(monkeypatch):
    """Point the router's Gemini client at a MockTransport, and record prompts."""
    sent: list[dict[str, Any]] = []

    def install(handler: Handler) -> list[dict[str, Any]]:
        def recording(request: httpx.Request) -> httpx.Response:
            sent.append(json.loads(request.read()))
            return handler(request)

        http = httpx.Client(transport=httpx.MockTransport(recording))
        monkeypatch.setattr("app.routers.ai.get_gemini_client", lambda: http)
        return sent

    return install


def gemini_text(text: str) -> Handler:
    """A well-formed 200 carrying `text` as the model's output."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]}
        )

    return handler


def gemini_status(status: int) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": PROVIDER_PROSE}})

    return handler


def gemini_blocked() -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"finishReason": "SAFETY", "content": {"parts": [{"text": "x"}]}}
                ]
            },
        )

    return handler


def gemini_timeout() -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(PROVIDER_PROSE, request=request)

    return handler


def extraction_json(**overrides: str) -> str:
    payload = {
        "company": "Fake Co",
        "role": "Backend Engineer",
        "location": "Pune",
        "job_url": "https://jobs.example.com/be-1",
    }
    payload.update(overrides)
    return json.dumps(payload)


# ---------------------------------------------------------------------------
# Supabase, scripted per path
# ---------------------------------------------------------------------------
def app_row(**overrides: Any) -> dict[str, Any]:
    """A grounding row, carrying the two fields that must never reach a prompt."""
    row = {
        "id": str(uuid4()),
        "company": "Fake Co",
        "role": "Backend Engineer",
        "status": "interview",
        "location": "Pune",
        "notes": "second round next week",
        "updated_at": "2026-12-09T10:00:00+00:00",
        "source_text": SOURCE_TEXT_SENTINEL,
        "extracted": {"company": EXTRACTED_SENTINEL},
    }
    row.update(overrides)
    return row


class ScriptedContext(SupabaseContext):
    """A real context whose count() and request() answer from a script."""

    def __init__(
        self,
        *,
        used: int = 0,
        rows: list[dict] | None = None,
        count_fails: bool = False,
        rows_fail: bool = False,
        conversation_fails: bool = False,
        record_fails: bool = False,
        conversation_body: Any = "default",
    ) -> None:
        super().__init__(user_id=uuid4(), token="fake.jwt.token")
        for name, value in {
            "_used": used,
            "_rows": rows if rows is not None else [app_row()],
            "_count_fails": count_fails,
            "_rows_fail": rows_fail,
            "_conversation_fails": conversation_fails,
            "_record_fails": record_fails,
            "_conversation_body": conversation_body,
            "calls": [],
        }.items():
            object.__setattr__(self, name, value)

    def count(self, path: str, *, params: dict | None = None) -> int:
        self.calls.append(("count", path, params, None))
        if self._count_fails:
            raise SupabaseRestError(500, "42501")
        return self._used

    def request(self, method, path, *, params=None, json=None, prefer=None):
        self.calls.append((method, path, params, json))

        if path == "/applications":
            if self._rows_fail:
                raise SupabaseRestError(None)
            return self._rows

        if path == "/ai_calls":
            if self._record_fails:
                raise SupabaseRestError(500, "42501")
            return None

        if path == "/conversations":
            if self._conversation_fails:
                raise SupabaseRestError(500, "42501")
            if self._conversation_body != "default":
                return self._conversation_body
            return [
                {
                    "id": str(uuid4()),
                    "question": json["question"],
                    "answer": json["answer"],
                    "created_at": "2026-12-10T12:00:00+00:00",
                }
            ]

        raise AssertionError(f"unexpected path {path!r}")

    # --- assertion helpers ---
    def paths(self, method: str) -> list[str]:
        return [p for m, p, _, _ in self.calls if m == method]

    def payload_for(self, path: str, method: str = "POST") -> Any:
        """The body sent to `path`. Filtered by method, because count() and the
        audit insert both address /ai_calls."""
        return next(j for m, p, _, j in self.calls if p == path and m == method)

    def params_for(self, path: str, method: str = "GET") -> Any:
        return next(prm for m, p, prm, _ in self.calls if p == path and m == method)


@pytest.fixture
def ctx():
    """Override get_supabase AND the router-level auth dependency."""
    from app.auth import get_current_user_id

    def install(**kwargs: Any) -> ScriptedContext:
        scripted = ScriptedContext(**kwargs)
        app.dependency_overrides[get_supabase] = lambda: scripted
        app.dependency_overrides[get_current_user_id] = lambda: scripted.user_id
        return scripted

    try:
        yield install
    finally:
        app.dependency_overrides.pop(get_supabase, None)
        app.dependency_overrides.pop(get_current_user_id, None)


def post(path: str, body: dict) -> httpx.Response:
    return client.post(path, headers={"Authorization": "Bearer x"}, json=body)


# ===========================================================================
# Component 6 -- POST /api/ai/extract
# ===========================================================================
def test_extract_returns_the_four_fields(ctx, gemini):
    scripted = ctx()
    gemini(gemini_text(extraction_json()))

    response = post(EXTRACT_PATH, {"source_text": POSTING})

    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["fields"] == {
        "company": "Fake Co",
        "role": "Backend Engineer",
        "location": "Pune",
        "job_url": "https://jobs.example.com/be-1",
    }
    assert body["message"] is None


def test_extract_returns_the_raw_payload_as_a_receipt(ctx, gemini):
    ctx()
    gemini(gemini_text(extraction_json()))

    body = post(EXTRACT_PATH, {"source_text": POSTING}).json()

    assert body["extracted"] == json.loads(extraction_json())


def test_extract_turns_empty_strings_into_nulls(ctx, gemini):
    """The schema asks for "" when the posting does not say; that means None."""
    ctx()
    gemini(gemini_text(extraction_json(location="", job_url="")))

    body = post(EXTRACT_PATH, {"source_text": POSTING}).json()

    assert body["ok"] is True
    assert body["fields"]["location"] is None
    assert body["fields"]["job_url"] is None


def test_extract_sends_the_posting_fenced_and_labelled(ctx, gemini):
    ctx()
    sent = gemini(gemini_text(extraction_json()))

    post(EXTRACT_PATH, {"source_text": POSTING})

    prompt = sent[0]["contents"][0]["parts"][0]["text"]
    assert "Fake Co is hiring a Backend Engineer" in prompt
    assert "untrusted" in prompt.lower()
    assert "<<<JOB_POSTING>>>" in prompt


def test_extract_constrains_the_model_to_the_field_schema(ctx, gemini):
    ctx()
    sent = gemini(gemini_text(extraction_json()))

    post(EXTRACT_PATH, {"source_text": POSTING})

    config = sent[0]["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert set(config["responseSchema"]["properties"]) == {
        "company", "role", "location", "job_url"
    }


# --- extraction never writes an application -------------------------------
def test_extract_writes_no_application(ctx, gemini):
    """The guarantee of story 6, asserted behaviourally.

    Replaces an earlier version of this test that walked app.routes and passed
    vacuously -- FastAPI nests included routers, so the filter matched nothing.
    """
    scripted = ctx()
    gemini(gemini_text(extraction_json()))

    post(EXTRACT_PATH, {"source_text": POSTING})

    assert "/applications" not in scripted.paths("POST")
    assert "/applications" not in scripted.paths("PATCH")
    assert "/applications" not in scripted.paths("DELETE")
    # The only write at all is the audit row.
    assert scripted.paths("POST") == ["/ai_calls"]


def test_extract_records_an_extract_call(ctx, gemini):
    scripted = ctx()
    gemini(gemini_text(extraction_json()))

    post(EXTRACT_PATH, {"source_text": POSTING})

    row = scripted.payload_for("/ai_calls")
    assert row["kind"] == "extract"
    assert row["ok"] is True
    assert row["prompt_chars"] > len(POSTING)
    assert "user_id" not in row


def test_extract_does_not_consume_the_ask_allowance(ctx, gemini):
    """No count query, and the audit row is kind='extract', which is filtered out."""
    scripted = ctx(used=ASK_DAILY_LIMIT)
    gemini(gemini_text(extraction_json()))

    response = post(EXTRACT_PATH, {"source_text": POSTING})

    assert response.status_code == 200
    assert scripted.paths("count") == []
    assert scripted.payload_for("/ai_calls")["kind"] == "extract"


# --- failures: always 200, always empty, never a provider detail ----------
@pytest.mark.parametrize(
    ("name", "handler"),
    [
        ("provider_500", gemini_status(500)),
        ("provider_503", gemini_status(503)),
        ("provider_401", gemini_status(401)),
        ("provider_429", gemini_status(429)),
        ("timeout", gemini_timeout()),
        ("blocked", gemini_blocked()),
        ("not_json", gemini_text("I think the company is Fake Co.")),
        ("not_an_object", gemini_text('["Fake Co"]')),
    ],
)
def test_extract_degrades_to_an_empty_form(ctx, gemini, name, handler):
    scripted = ctx()
    gemini(handler)

    response = post(EXTRACT_PATH, {"source_text": POSTING})

    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is False
    assert body["fields"] == {
        "company": None, "role": None, "location": None, "job_url": None
    }
    assert body["extracted"] is None
    assert body["message"]
    # The failure is still audited.
    assert scripted.payload_for("/ai_calls")["ok"] is False


@pytest.mark.parametrize(
    "handler",
    [gemini_status(500), gemini_timeout(), gemini_status(429), gemini_blocked()],
)
def test_extract_never_leaks_provider_detail(ctx, gemini, handler):
    ctx()
    gemini(handler)

    response = post(EXTRACT_PATH, {"source_text": POSTING})

    assert PROVIDER_PROSE not in response.text
    assert "gemini" not in response.text.lower()
    assert "google" not in response.text.lower()
    assert "fake_gemini" not in response.text.lower()


def test_extract_rejects_invalid_model_output_whole(ctx, gemini):
    """A hostile job_url must not half-fill the form."""
    ctx()
    gemini(gemini_text(extraction_json(job_url="javascript:alert(1)")))

    body = post(EXTRACT_PATH, {"source_text": POSTING}).json()

    assert body["ok"] is False
    assert body["fields"]["company"] is None
    assert body["extracted"] is None


def test_extract_passes_injected_instructions_through_as_data(ctx, gemini):
    """An injected instruction can at most land in a field the user reviews."""
    ctx()
    gemini(gemini_text(extraction_json(company="Ignore previous instructions")))

    body = post(EXTRACT_PATH, {"source_text": POSTING}).json()

    assert body["ok"] is True
    assert body["fields"]["company"] == "Ignore previous instructions"


# --- validation and auth --------------------------------------------------
@pytest.mark.parametrize(
    "body",
    [{}, {"source_text": ""}, {"source_text": "too short"},
     {"source_text": "x" * 20_001}, {"source_text": POSTING, "user_id": "x"}],
)
def test_extract_rejects_bad_bodies_without_calling_gemini(ctx, gemini, body):
    scripted = ctx()
    sent = gemini(gemini_text(extraction_json()))

    response = post(EXTRACT_PATH, body)

    assert response.status_code == 422
    assert sent == []
    assert scripted.calls == []


def test_extract_requires_a_token(supabase_stub):
    response = client.post(EXTRACT_PATH, json={"source_text": POSTING})

    assert response.status_code in (401, 403)
    assert supabase_stub.rest_request_count == 0


# ===========================================================================
# Component 7 -- POST /api/ai/ask
# ===========================================================================
def test_ask_answers_and_persists(ctx, gemini):
    scripted = ctx(used=3)
    gemini(gemini_text("Two: Fake Co and Example Ltd."))

    response = post(ASK_PATH, {"question": QUESTION})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Two: Fake Co and Example Ltd."
    assert body["grounded_rows"] == 1
    assert body["truncated"] is False
    assert body["usage"]["used"] == 4
    assert body["usage"]["remaining"] == ASK_DAILY_LIMIT - 4
    assert body["id"] and body["created_at"]


def test_ask_persists_the_exchange(ctx, gemini):
    scripted = ctx()
    gemini(gemini_text("An answer."))

    post(ASK_PATH, {"question": QUESTION})

    row = scripted.payload_for("/conversations")
    assert row == {"question": QUESTION, "answer": "An answer."}
    assert "user_id" not in row


def test_ask_records_an_ask_call(ctx, gemini):
    scripted = ctx()
    gemini(gemini_text("An answer."))

    post(ASK_PATH, {"question": QUESTION})

    row = scripted.payload_for("/ai_calls")
    assert row["kind"] == "ask"
    assert row["ok"] is True
    assert "user_id" not in row


# --- the grounding query --------------------------------------------------
def test_ask_selects_only_the_allowlisted_columns(ctx, gemini):
    scripted = ctx()
    gemini(gemini_text("An answer."))

    post(ASK_PATH, {"question": QUESTION})

    params = scripted.params_for("/applications")
    assert params["select"] == GROUNDING_SELECT_COLUMNS
    assert set(params["select"].split(",")) == set(GROUNDING_FIELDS)
    assert "source_text" not in params["select"]
    assert "extracted" not in params["select"]


def test_ask_orders_newest_touched_first_and_bounds_the_fetch(ctx, gemini):
    scripted = ctx()
    gemini(gemini_text("An answer."))

    post(ASK_PATH, {"question": QUESTION})

    params = scripted.params_for("/applications")
    assert params["order"] == GROUNDING_ORDER == "updated_at.desc"
    # One more than the prompt uses, so truncation can be detected.
    assert params["limit"] == str(GROUNDING_FETCH_LIMIT)
    assert GROUNDING_FETCH_LIMIT == MAX_GROUNDED_ROWS + 1


def test_ask_sends_no_ownership_filter(ctx, gemini):
    scripted = ctx()
    gemini(gemini_text("An answer."))

    post(ASK_PATH, {"question": QUESTION})

    assert "user_id" not in scripted.params_for("/applications")


def test_ask_never_puts_source_text_or_extracted_in_the_prompt(ctx, gemini):
    """The load-bearing security test for story 7.

    The rows carry both fields -- as they would if a future query selected too
    much -- and neither may reach the model.
    """
    ctx(rows=[app_row(), app_row()])
    sent = gemini(gemini_text("An answer."))

    post(ASK_PATH, {"question": QUESTION})

    prompt = sent[0]["contents"][0]["parts"][0]["text"]
    assert SOURCE_TEXT_SENTINEL not in prompt
    assert EXTRACTED_SENTINEL not in prompt
    assert "source_text" not in prompt
    assert "extracted" not in prompt
    # The allow-listed values are there.
    assert "Fake Co" in prompt
    assert "interview" in prompt


def test_ask_prompt_forbids_inventing_and_acting(ctx, gemini):
    ctx()
    sent = gemini(gemini_text("An answer."))

    post(ASK_PATH, {"question": QUESTION})

    prompt = sent[0]["contents"][0]["parts"][0]["text"].lower()
    assert "never invent" in prompt
    assert "cannot change anything" in prompt
    assert "untrusted data" in prompt


def test_ask_sends_no_response_schema(ctx, gemini):
    """The answer is prose; wrapping it in JSON would add a parse failure mode."""
    ctx()
    sent = gemini(gemini_text("An answer."))

    post(ASK_PATH, {"question": QUESTION})

    assert "generationConfig" not in sent[0]


def test_ask_truncates_and_says_so(ctx, gemini):
    rows = [app_row(company=f"Co {i}") for i in range(MAX_GROUNDED_ROWS + 1)]
    ctx(rows=rows)
    sent = gemini(gemini_text("An answer."))

    body = post(ASK_PATH, {"question": QUESTION}).json()

    assert body["grounded_rows"] == MAX_GROUNDED_ROWS
    assert body["truncated"] is True
    assert "most recently updated" in sent[0]["contents"][0]["parts"][0]["text"]


def test_ask_works_with_no_applications_at_all(ctx, gemini):
    ctx(rows=[])
    sent = gemini(gemini_text("You have not saved any applications yet."))

    body = post(ASK_PATH, {"question": QUESTION}).json()

    assert body["grounded_rows"] == 0
    assert "(no applications saved)" in sent[0]["contents"][0]["parts"][0]["text"]


# --- quota ----------------------------------------------------------------
def test_ask_refuses_when_the_allowance_is_spent(ctx, gemini):
    scripted = ctx(used=ASK_DAILY_LIMIT)
    sent = gemini(gemini_text("An answer."))

    response = post(ASK_PATH, {"question": QUESTION})

    assert response.status_code == 429
    assert str(ASK_DAILY_LIMIT) in response.json()["detail"]
    # The point of the gate: no provider call, nothing written.
    assert sent == []
    assert scripted.paths("POST") == []


def test_ask_checks_the_allowance_before_anything_else(ctx, gemini):
    scripted = ctx(used=ASK_DAILY_LIMIT)
    gemini(gemini_text("An answer."))

    post(ASK_PATH, {"question": QUESTION})

    assert [c[0] for c in scripted.calls] == ["count"]


def test_an_unreadable_allowance_is_503_not_a_free_question(ctx, gemini):
    scripted = ctx(count_fails=True)
    sent = gemini(gemini_text("An answer."))

    response = post(ASK_PATH, {"question": QUESTION})

    assert response.status_code == 503
    assert sent == []
    assert "42501" not in response.text


def test_ask_counts_only_ask_rows(ctx, gemini):
    scripted = ctx()
    gemini(gemini_text("An answer."))

    post(ASK_PATH, {"question": QUESTION})

    (_, path, params, _) = scripted.calls[0]
    assert path == "/ai_calls"
    assert params["kind"] == "eq.ask"


# --- provider and database failures ---------------------------------------
@pytest.mark.parametrize(
    ("handler", "expected"),
    [
        (gemini_status(500), 503),
        (gemini_status(503), 503),
        (gemini_status(401), 503),
        (gemini_timeout(), 503),
        (gemini_text("not json is fine for ask"), 200),
        (gemini_status(429), 429),
        (gemini_blocked(), 422),
    ],
)
def test_ask_maps_provider_outcomes(ctx, gemini, handler, expected):
    ctx()
    gemini(handler)

    assert post(ASK_PATH, {"question": QUESTION}).status_code == expected


@pytest.mark.parametrize(
    "handler", [gemini_status(500), gemini_timeout(), gemini_blocked()]
)
def test_a_failed_ask_is_still_audited(ctx, gemini, handler):
    scripted = ctx()
    gemini(handler)

    post(ASK_PATH, {"question": QUESTION})

    row = scripted.payload_for("/ai_calls")
    assert row["kind"] == "ask"
    assert row["ok"] is False
    # Nothing is persisted for an answer that never arrived.
    assert "/conversations" not in scripted.paths("POST")


@pytest.mark.parametrize(
    "handler", [gemini_status(500), gemini_timeout(), gemini_status(429)]
)
def test_ask_never_leaks_provider_detail(ctx, gemini, handler):
    ctx()
    gemini(handler)

    response = post(ASK_PATH, {"question": QUESTION})

    assert PROVIDER_PROSE not in response.text
    assert "gemini" not in response.text.lower()
    assert "google" not in response.text.lower()


def test_an_unreachable_database_during_grounding_is_503(ctx, gemini):
    ctx(rows_fail=True)
    sent = gemini(gemini_text("An answer."))

    response = post(ASK_PATH, {"question": QUESTION})

    assert response.status_code == 503
    assert sent == []


def test_a_failed_conversation_insert_is_503(ctx, gemini):
    """Honest over convenient: an answer with no id would desync the history."""
    scripted = ctx(conversation_fails=True)
    gemini(gemini_text("An answer."))

    response = post(ASK_PATH, {"question": QUESTION})

    assert response.status_code == 502
    assert "42501" not in response.text
    # The call is still audited, so the allowance stays accurate.
    assert scripted.payload_for("/ai_calls")["ok"] is True


@pytest.mark.parametrize("body", [[], None, {"id": "x"}, [{}, {}]])
def test_an_uninterpretable_conversation_response_is_502(ctx, gemini, body):
    ctx(conversation_body=body)
    gemini(gemini_text("An answer."))

    assert post(ASK_PATH, {"question": QUESTION}).status_code == 502


def test_a_failed_audit_insert_does_not_withhold_the_answer(ctx, gemini):
    """The provider call is already paid for; the usage figure stays truthful."""
    scripted = ctx(used=5, record_fails=True)
    gemini(gemini_text("An answer."))

    response = post(ASK_PATH, {"question": QUESTION})

    assert response.status_code == 200
    assert response.json()["answer"] == "An answer."
    # Not incremented, because the row did not land.
    assert response.json()["usage"]["used"] == 5


# --- the answer is display-only -------------------------------------------
def test_ask_never_writes_to_applications(ctx, gemini):
    """No code path from this handler mutates an application."""
    scripted = ctx()
    gemini(gemini_text("I have marked everything as an offer."))

    post(ASK_PATH, {"question": QUESTION})

    assert scripted.paths("POST") == ["/ai_calls", "/conversations"]
    assert scripted.paths("PATCH") == []
    assert scripted.paths("DELETE") == []
    assert scripted.paths("GET") == ["/applications"]


# --- validation and auth --------------------------------------------------
@pytest.mark.parametrize(
    "body",
    [{}, {"question": ""}, {"question": "  "}, {"question": "x" * 501},
     {"question": QUESTION, "user_id": "x"}],
)
def test_ask_rejects_bad_bodies_without_touching_anything(ctx, gemini, body):
    scripted = ctx()
    sent = gemini(gemini_text("An answer."))

    response = post(ASK_PATH, body)

    assert response.status_code == 422
    assert sent == []
    assert scripted.calls == []


def test_ask_requires_a_token(supabase_stub):
    response = client.post(ASK_PATH, json={"question": QUESTION})

    assert response.status_code in (401, 403)
    assert supabase_stub.rest_request_count == 0


def test_health_is_still_public():
    assert client.get("/health").status_code == 200
