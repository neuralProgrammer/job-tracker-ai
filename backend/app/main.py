
"""FastAPI application for the Job Tracker API.

Scope so far: the application object, configuration, CORS, /health, and the
authenticated application routes added in P2 component 3.
"""

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.config import get_settings
from app.db import get_http_client
from app.gemini import (
    close_client as close_gemini_client,
    create_client as create_gemini_client,
)
from app.routers import ai, applications


APP_VERSION = "0.1.0"
SERVICE_NAME = "job-tracker-api"

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize and release shared external-service HTTP clients."""

    # Construct the Gemini HTTP client at application startup.
    # This does not make a request to Google's API.
    create_gemini_client()

    try:
        yield
    finally:
        # Preserve the existing Supabase client cleanup.
        try:
            if get_http_client.cache_info().currsize:
                get_http_client().close()
        finally:
            get_http_client.cache_clear()

            # Always close the Gemini client, even if Supabase cleanup fails.
            close_gemini_client()


app = FastAPI(
    title="Job Tracker API",
    version=APP_VERSION,
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


class HealthResponse(BaseModel):
    """Response body for the public liveness endpoint."""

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
    """Return process liveness without checking external dependencies."""

    return HealthResponse(
        status="ok",
        service=SERVICE_NAME,
        version=APP_VERSION,
    )


# Authenticated application routes.
# Authentication remains attached to the router, not the whole application.
app.include_router(applications.router)

# Authenticated AI routes (P3). Same rule: authentication is on the router.
app.include_router(ai.router)
