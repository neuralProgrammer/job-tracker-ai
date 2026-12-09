# Job Tracker with AI Copilot

A job seeker tracks their own applications, with an AI copilot that pre-fills a
form from a pasted job description and answers questions grounded in the user's
own rows.

Stack: FastAPI · Supabase (Postgres + Auth) · Gemini Flash Lite · Expo/React
Native web · Render. See `spec.md` for scope and `DECISIONS.md` for why things
are the way they are.

**Status: P1.** Schema and row-level security applied, backend skeleton and
`/health` running locally. Nothing deployed yet.

---

## Backend: local setup

Python 3.12 or newer. From the repository root:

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
process from starting rather than surfacing as a 500 later.

Run it:

```bash
uvicorn app.main:app --reload
```

Then:

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok","service":"job-tracker-api","version":"0.1.0"}
```

Interactive docs at <http://127.0.0.1:8000/docs>.

### About `/health`

Liveness only — it reports that the process is serving and checks no external
dependency. Render's free tier sleeps after 15 idle minutes and takes 30 to 50
seconds to wake, so the frontend calls `/health` on load and shows a waking
state until it answers. Its response time is the signal, which is why it does no
database or Gemini work. `HEAD` returns 405; only `GET` is supported.

## Backend: tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -v
```

`requirements-dev.txt` includes the production pins by reference, so the two
files cannot drift. Render installs `requirements.txt` only.

## Database

Migrations are plain `.sql` files, applied in order by pasting them into the
Supabase SQL editor:

1. `migrations/001_schema.sql` — three tables, the `updated_at` trigger, two indexes.
2. `migrations/002_rls.sql` — row-level security, revokes, least-privilege grants, eight policies.

They are written to run once against an empty project. `001` uses plain
`CREATE TABLE`, so a second run fails loudly rather than silently skipping a
changed definition; `002` is re-runnable.

### Restoring from an empty project

Supabase's free tier pauses a project after 7 days of inactivity and there are no
backups. Nothing in this app is irreplaceable, so recovery is: create a project,
apply the two migrations in order, update `SUPABASE_URL` and
`SUPABASE_PUBLISHABLE_KEY`, and sign up again. Note that `user_id` defaults to
`auth.uid()`, so rows must be created through the API or an authenticated
session — inserts from the SQL editor fail the `NOT NULL`.
