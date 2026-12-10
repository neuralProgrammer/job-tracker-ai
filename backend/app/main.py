"""FastAPI application for the Job Tracker API.

Scope so far: the application object, configuration, CORS, /health, and the
authenticated application routes added in P2 component 3.

Authentication is attached to the routers that carry the /api prefix, never to
this application object and never as middleware, so /health stays public by
construction rather than by review.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Literal

from app.config import get_settings
from app.db import get_http_client
from app.routers import applications

# Single source of truth for the version. Passed to FastAPI, which publishes it
# in /openapi.json, and returned by /health, so the documented version and the
# reported version cannot drift apart.
APP_VERSION = "0.1.0"
SERVICE_NAME = "job-tracker-api"

# Built at import time, not inside a request handler. A missing or malformed
# variable therefore stops the process from starting, which on Render surfaces
# as a failed deploy instead of an app that accepts traffic and then 500s.
settings = get_settings()

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Release the shared HTTP client when the process shuts down.

    The gap P2 component 2 left open deliberately, closed here because this is
    the module that owns the application object. Until now the pooled client
    lived for the life of the process and its sockets were reclaimed by the OS
    at exit -- harmless but untidy.

    Nothing happens on startup. Building the client here would make a cold
    start depend on Supabase being reachable at that moment, which is the
    reason it is lazy in the first place; it is built on the first request that
    needs it.

    On shutdown the cache is consulted before being used, so a process that
    never served a database request does not construct a client purely to close
    it. The close is wrapped so that a failure cannot prevent cache_clear:
    leaving a closed client in the cache would hand it to the next startup in
    the same process (which is how the test suite runs), where every request
    would fail on a client that is already shut.
    """
    yield

    try:
        if get_http_client.cache_info().currsize:
            get_http_client().close()
    finally:
        get_http_client.cache_clear()


# No `dependencies=` argument here, and this is deliberate rather than an
# omission: a dependency passed to FastAPI() applies to every route, /health
# included. Authentication lives on the APIRouter objects that carry the /api
# prefix, never on the application and never as middleware, so /health cannot
# acquire an auth requirement by accident. tests/test_health.py asserts that
# the /health route has no dependencies, which is what turns this comment into
# something that fails loudly if it stops being true.
app = FastAPI(
    title="Job Tracker API",
    version=APP_VERSION,
    lifespan=lifespan,
)

# The browser client is served from a different origin (Expo web on localhost in
# development, a separate Render service in production), so any request carrying
# an Authorization header triggers a CORS preflight. This middleware answers it.
#
# allow_credentials is off: this API authenticates with an Authorization header
# and never a cookie, so credentialed cross-origin requests are never needed.
# Keeping it off also removes the temptation to use a wildcard origin, which
# allow_credentials=True would forbid anyway.
#
# Methods and headers are listed explicitly rather than "*", matching the verbs
# in the endpoint table and the two headers the client actually sends. Note that
# Starlette adds the CORS-safelisted request headers (Accept, Accept-Language,
# Content-Language) to the allow list of its own accord, so the response
# advertises more than the two named here.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


class HealthResponse(BaseModel):
    """Body of GET /health.

    Three fields, all constants. status is typed Literal["ok"] because that is
    the only value this endpoint can return: if the process cannot serve, the
    client gets a connection error or Render's 502, not a different status
    string. Typing it this way documents that in /docs instead of implying a
    set of values that does not exist.

    Nothing from Settings or the environment appears here. This is an
    unauthenticated endpoint on a public URL, so the body is boring by
    construction rather than by review.
    """

    status: Literal["ok"]
    service: str
    version: str


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["meta"],
    summary="Liveness probe",
)
async def health() -> HealthResponse:
    """Report that this process is serving. Nothing else.

    Liveness only: no database query, no Gemini call, no JWKS fetch, no
    outbound network of any kind. The reason is that this endpoint's job (spec
    section 3) is the cold-start probe -- Render free sleeps after 15 idle
    minutes and takes 30 to 50 seconds to wake, and the frontend fires /health
    on load to show a waking state. The response time IS the signal the UI
    reads, so a dependency check would inflate the very number being measured.

    Three further reasons, worth having straight:
    * A Gemini call here would spend quota on every page load, against a 500
      per day budget shared by every reviewer.
    * Supabase free pauses after 7 days idle, so a database check would fail
      exactly when the tracker is otherwise fine, reporting "down" for
      something recoverable.
    * Liveness answers "should I be restarted", readiness answers "should I
      receive traffic". If a health check fails on someone else's outage,
      Render restarts a healthy process, which cannot help.

    If a deep check is ever wanted it belongs at a separate /health/ready, so
    this one stays cheap.

    Declared async rather than sync on purpose: FastAPI runs a sync handler in a
    threadpool, and this one performs no I/O, so async avoids a pointless
    thread dispatch on an endpoint whose whole point is being fast.
    """
    return HealthResponse(status="ok", service=SERVICE_NAME, version=APP_VERSION)


# Registered after /health, so the public probe is defined on the application
# and the authenticated surface arrives as a router that carries its own
# dependency. The router owns its /api/applications prefix rather than taking
# one here, so the path lives in one place next to the handlers that serve it.
app.include_router(applications.router)
