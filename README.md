# Job Tracker with AI Copilot

A job seeker tracks their own applications, with an AI copilot that pre-fills a
form from a pasted job description and answers questions grounded in the user's
own rows.

Stack: FastAPI · Supabase (Postgres + Auth) · Gemini Flash Lite · Expo/React
Native web · Render. See `SPEC.md` for scope and `DECISIONS.md` for why things
are the way they are.

**Status: P1 complete.** Schema and row-level security applied, backend skeleton
and `/health` deployed and verified live. No authentication, CRUD, AI or frontend
yet — see [What is not built yet](#what-is-not-built-yet).

---

## Live

| | URL |
|---|---|
| Health | <https://job-tracker-ai-7bb7.onrender.com/health> |
| Interactive docs | <https://job-tracker-ai-7bb7.onrender.com/docs> |
| OpenAPI schema | <https://job-tracker-ai-7bb7.onrender.com/openapi.json> |

```bash
curl https://job-tracker-ai-7bb7.onrender.com/health
# {"status":"ok","service":"job-tracker-api","version":"0.1.0"}
```

**The first request after a quiet period takes 30–50 seconds.** Render's free
tier sleeps a service after 15 idle minutes, and the next request pays the cold
start. This is why `/health` exists and why it checks nothing external: the
frontend calls it on load and shows a waking state until it answers. If the
request appears to hang, it is waking, not broken.

Separately, Supabase's free tier **pauses a project after 7 days of
inactivity**, which needs a manual resume from the dashboard. If nobody has
touched the app for a week, resume the project before testing.

## Repository layout

```
job-tracker-ai/
├── backend/            <- Render's root directory
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py   <- Settings, validated at import
│   │   └── main.py     <- app, CORS, /health
│   ├── tests/
│   │   ├── conftest.py
│   │   └── test_health.py
│   ├── .env.example
│   ├── requirements.txt
│   └── requirements-dev.txt
├── migrations/         <- applied by hand, see Database
│   ├── 001_schema.sql
│   └── 002_rls.sql
├── README.md
├── SPEC.md
└── DECISIONS.md
```

The backend lives in `backend/`, so **every command below runs from there**, not
from the repository root. Render is configured with the same root directory,
which is why its build and start commands have no `cd` in them.

## Backend: local setup

Python 3.12. From `backend/`:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill it in:

| Variable | Required | Notes |
|---|---|---|
| `SUPABASE_URL` | yes | Project URL. The JWT issuer and JWKS URL are derived from it. |
| `SUPABASE_PUBLISHABLE_KEY` | yes | The key formerly called "anon". |
| `GEMINI_API_KEY` | yes | Flash Lite. |
| `ALLOWED_ORIGINS` | no | Comma-separated browser origins. Defaults to `http://localhost:8081`. |

Configuration is validated at import time, so a missing variable stops the
process from starting rather than surfacing as a 500 later. The backend models
no field for a Supabase secret key and never needs one: tenancy is enforced by
Postgres against the caller's forwarded JWT.

Run it:

```bash
uvicorn app.main:app --reload
```

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok","service":"job-tracker-api","version":"0.1.0"}
```

Interactive docs at <http://127.0.0.1:8000/docs>.

### About `/health`

Liveness only — it reports that the process is serving and checks no external
dependency. Its response time is the signal the frontend reads for the cold
start above, which is why it does no database or Gemini work. `HEAD` returns
405; only `GET` is supported, because nothing in the design probes with `HEAD`.

## Backend: tests

From `backend/`:

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

17 tests. `requirements-dev.txt` includes the production pins by reference, so
the two files cannot drift; Render installs `requirements.txt` only.

Expect one warning — a Starlette deprecation notice about `TestClient`'s `httpx`
backend. It is not a failure and is left for the next dependency review.

## Database

Migrations are plain `.sql` files in `migrations/`, applied in order by pasting
them into the Supabase SQL editor. There is no migration tool and no connection
string held anywhere.

1. `001_schema.sql` — three tables, the `updated_at` trigger, two indexes.
2. `002_rls.sql` — row-level security, revokes, least-privilege grants, eight policies.

**`001_schema.sql` is designed to run exactly once, against an empty project.**
Running it a second time fails with `ERROR: 42P07: relation "applications"
already exists`. That error means the schema is already applied — it is the
intended behaviour, not a broken setup. It uses plain `CREATE TABLE` rather than
`IF NOT EXISTS` precisely so that a re-run fails loudly instead of silently
skipping a changed definition. `002_rls.sql` is re-runnable.

Note that `user_id` defaults to `auth.uid()`, so rows can only be created
through an authenticated session. Inserts from the SQL editor fail the
`NOT NULL` — that is the tenancy defence working, and it means seed data goes in
through the API.

### Restoring from an empty project

Supabase's free tier pauses after 7 days of inactivity and there are no backups.
Nothing here is irreplaceable, so recovery is: create a project, apply the two
migrations in order, update `SUPABASE_URL` and `SUPABASE_PUBLISHABLE_KEY` in
`backend/.env` and in Render, and sign up again.

## Deployment

Backend only. The Expo frontend is not deployed yet.

| Setting | Value |
|---|---|
| Service | `job-tracker-ai` (Render Web Service, free tier) |
| Repository / branch | `neuralProgrammer/job-tracker-ai`, `main` |
| Region | Singapore |
| Root directory | `backend/` |
| Build command | `pip install -r requirements.txt` |
| Start command | `uvicorn app.main:app --host 0.0.0.0 --port $PORT` |
| Python version | 3.12.7, pinned via the `PYTHON_VERSION` environment variable |

`--host 0.0.0.0` is required: the default binds to localhost and Render's proxy
could not reach it. `$PORT` is injected by Render and must not be hardcoded.

Environment variables set in Render: `PYTHON_VERSION`, `SUPABASE_URL`,
`SUPABASE_PUBLISHABLE_KEY`, `GEMINI_API_KEY`, `ALLOWED_ORIGINS`. No Supabase
secret key and no JWT secret are set, and the application models neither.

Deploying is a push to `main`; Render builds from the latest commit. Pinning
`PYTHON_VERSION` to the version used locally is what keeps the dependency
resolution the same in both places — `requirements.txt` pins direct dependencies
only, so transitive versions are resolved per platform.

Render runs in Singapore and the Supabase project is in Tokyo, so every
database round trip crosses that hop. Irrelevant for a handful of queries per
request at this scale; worth knowing before blaming the application for latency.

## What is not built yet

No signup or login, no JWT verification, no protected endpoints, no CRUD, no
Supabase client, no Gemini integration, no conversation persistence, no
frontend. `/health` is the only route. Later phases: P2 authentication and CRUD,
P3 the AI copilot, P4 the Expo frontend.

## Frontend

Vite + React single-page app in `frontend/`. Authentication is Supabase Auth
directly from the browser; the access token is attached to backend calls as a
Bearer token. See DECISIONS.md for why this is not Expo.

    cd frontend
    copy .env.example .env.local   # then fill in your values
    npm install
    npm run dev

Environment variables, all public and inlined into the bundle at build time:

| Variable | Purpose |
|---|---|
| `VITE_SUPABASE_URL` | Supabase project URL |
| `VITE_SUPABASE_PUBLISHABLE_KEY` | Publishable key. Public by design; tenancy is enforced by RLS. |
| `VITE_API_BASE_URL` | Base URL of the FastAPI service |

The Supabase secret / service-role key is used by neither the frontend nor the
backend, so there is no copy of it to leak.

Because Vite inlines `VITE_*` at build time, these three variables must be set
in the Render static-site environment *before* the build runs, not at runtime.
