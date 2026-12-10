# Decisions

Each entry: what was chosen, what was rejected, and the reason. Newest phase last.
Reasoning that belongs next to the code lives in comments; this file is the index.

## P1 — Backend skeleton and schema

### Migrations are numbered `.sql` files applied by paste
`migrations/001_schema.sql`, `002_rls.sql`, pasted into the Supabase SQL editor.
Rejected: the Supabase CLI and `psql`, both of which mean a new tool and a
connection secret for a 1.5-day build. Cost accepted: the database keeps no
record of which migrations have run, which is fine at three files and would not
be at thirty.

### Plain `CREATE TABLE`, not `IF NOT EXISTS`
A second run fails loudly, which is information: the database is not in the
state we assumed. `IF NOT EXISTS` silently skips a changed definition and leaves
us believing a migration applied when it did not. Trigger functions use
`CREATE OR REPLACE`; policies, which have no such form, use
`DROP POLICY IF EXISTS` first.

### `status` is text + CHECK, not a Postgres ENUM
Same protection against junk values; adding a status later is a one-line
migration rather than `ALTER TYPE`.

### `user_id` defaults to `auth.uid()`
A client cannot claim another user's ID on insert. Consequence accepted: inserts
from a connection with no JWT fail the `NOT NULL`, so seed data is created
through the API rather than in SQL.

### `002_rls.sql` revokes before it grants
The project setup notes said "grant access to new tables" was off. It was not —
`anon` and `authenticated` had been granted privileges on all three tables
automatically, which a query against `information_schema.role_table_grants`
established after 001 was applied. The migration therefore strips privileges
before issuing its own rather than assuming a clean slate.

### `TRUNCATE` and `REFERENCES` are never granted
`TRUNCATE` is not subject to row-level security, so no policy can constrain it;
one logged-in user could wipe every user's rows. `REFERENCES` lets a role point
a foreign key at these tables, and FK validation also bypasses RLS, giving an
existence oracle over other users' rows and a way to block their deletion.
Unexploitable today because `authenticated` lacks `CREATE` on schema `public`,
which is the point: privilege with no purpose. `TRIGGER` withheld likewise.

### `ai_calls` grants SELECT and INSERT only
That table is the rate limiter. DELETE would let a user clear today's rows and
reset their own daily quota; UPDATE would let them corrupt the count. The cap is
enforceable only because the privileges are absent.

### Policies are per operation, not `FOR ALL`
Eight policies instead of three. A `FOR ALL` policy would already permit any
operation whose privilege later appeared, and this project has been observed
granting privileges nobody asked for. Table privileges and row policies are two
gates; keeping policies per operation keeps them independent.

### No column-level UPDATE grants
Rejected in favour of `WITH CHECK (auth.uid() = user_id)` on the update policy,
which already rejects reassigning a row to another user. Column grants need
upkeep on every schema change, which is a forgetting-shaped hazard.

### Project default privileges left unchanged
Rejected altering them so future tables are not auto-granted: a schema-wide
setting change buried in a table migration is less visible than an explicit
revoke in each migration.

### `service_role` left untouched
The backend holds no service-role key, so the role is unreachable from our
deployment; it bypasses RLS by design in any case; and the platform may rely on
it internally.

### `pydantic-settings` added as a dependency
**New library, approved deliberately.** Rejected: plain `os.environ` with a
hand-rolled check, which adds no dependency. Chosen because Settings is built at
import time, so a missing variable stops the process from starting and Render
reports a failed deploy, instead of the app accepting traffic and returning 500s
at request time. Small addition in practice — FastAPI already brings pydantic v2.

### `ALLOWED_ORIGINS`, comma-separated, replaces `FRONTEND_ORIGIN`
A fourth environment variable beyond the three in the spec. The deployed
frontend URL is unknown until the story-5 deploy and differs per environment, so
hardcoding the list would mean editing code at deploy time. Typed `str` rather
than `list[str]` because pydantic-settings parses a list field from the
environment as JSON, which would require `'["a","b"]'` in the env file.

### CORS `allow_credentials` is off
The API authenticates with an `Authorization` header, never a cookie, so
credentialed cross-origin requests are never needed. Also removes any
temptation to use a wildcard origin, which `allow_credentials=True` forbids.

### The JWT dependency is deferred to P2
Verification code written in P1 would protect no route and so could not be
tested against a real token. It arrives with `GET /api/applications`, where it
is exercised immediately.

### Direct dependencies pinned exactly; transitive left to the resolver
`==` pins mean Render installs what was tested. Pinning the full freeze would be
more reproducible but turns every upgrade into a manual merge — the wrong trade
at this size.

### Settings field names follow the existing environment
`supabase_publishable_key` reads `SUPABASE_PUBLISHABLE_KEY`, the variable that
already existed, rather than renaming it to `SUPABASE_ANON_KEY` to match an
earlier draft of the spec. Config should adapt to a working environment, not the
reverse. `FRONTEND_ORIGIN` is the exception and does get renamed, because its
meaning changed from one origin to a comma-separated list.

### `SUPABASE_SECRET_KEY` is modelled nowhere in `Settings`
That key bypasses row-level security; this backend never needs to, because it
forwards the caller's JWT and lets Postgres enforce tenancy per row. Omitting
the field means no code path can read it even if the variable is set — the
absence is enforced in code rather than left to discipline. Outstanding: the
variable should also be removed from `.env`, `.env.example` and Render, since an
unused key in an environment is still a key that can leak.

### `GEMINI_MODEL` is a constant in P2, not a setting
Nothing in P1 calls Gemini, so a field now would be configuration with no reader
and no test. The spec commits to Flash Lite only — one model, no routing — so the
identifier is a property of the design, not per-deployment configuration, and an
env var that is never varied is just a less readable constant. Pinning it in code
also stops a misconfigured environment from silently selecting a
20-requests-per-day model and exhausting the quota.

### `extra="ignore"` on `Settings`, for a verified reason
Tested rather than assumed: `extra="forbid"` ignores unknown variables in
`os.environ` entirely (Render's `PORT` and `RENDER_*` pass either way) and
rejects only unknown keys inside the `.env` file. "ignore" is kept because `.env`
legitimately holds variables this class does not model. "forbid" would be a
useful development tripwire but offers no protection on Render, where variables
are injected directly rather than through a file — so the asymmetry is not worth
the boot failures.

### `/health` is liveness only
No Supabase query, no Gemini call, no JWKS fetch, no outbound network. Its job
(spec section 3) is the cold-start probe, so its response time is the signal the
frontend reads and a dependency check would inflate the number being measured. A
Gemini call would also spend quota on every page load against a 500 per day
budget; a Supabase check would fail while the project is paused, reporting "down"
for something recoverable; and a health check that fails on someone else's outage
makes Render restart a healthy process. If a deep check is ever wanted it belongs
at a separate `/health/ready`.

### `/health` lives on the app, not on a router
Registered directly on `FastAPI()` with no `dependencies=` argument, rather than
in `app/routers/`. Authentication in P2 goes on the routers carrying the `/api`
prefix, never on the application and never as middleware, so `/health` cannot
acquire an auth requirement by accident. `tests/test_health.py` asserts the
route's resolved dependency list is empty, which makes the invariant fail loudly
rather than silently.

### `HEAD /health` returns 405, deliberately
The component plan assumed Starlette adds `HEAD` to routes declaring `GET`.
Tested: it does not. Left as 405 rather than "fixed", because nothing in the
design needs it — the frontend probe and Render's health check both use `GET`,
and spec section 3 rejects a self-pinging timer, so there is no uptime monitor to
accommodate. Supporting it would be one decorator change. The test pins 405 so
the choice stays deliberate.

### Test dependencies live in `requirements-dev.txt`
`pytest` and `httpx` (required by `TestClient`), with the production set included
by reference via `-r requirements.txt` so the pins have one home. Render installs
`requirements.txt` only, so no test machinery ships to production.

## P1 deployment

### Deployed at the end of P1, not after story 5
The spec's build order said deploy after story 5. The backend went up at the end
of P1 instead, before any feature depended on it. Earlier is strictly safer: the
deploy path — root directory, Python version, host and port binding, environment
variables — is the least predictable part of a free-tier build, and finding a
problem there while the only route is `/health` costs minutes rather than a
debugging session tangled up with new feature code.

### Render root directory is `backend/`
The repository holds `backend/` alongside root-level `migrations/`, `README.md`,
`SPEC.md` and `DECISIONS.md`, so Render's root directory is set to `backend/` and
its build and start commands need no `cd`. Consequence to remember: every local
command runs from `backend/` too, and `requirements.txt` paths in documentation
are relative to it.

### Start command binds `0.0.0.0` and uses `$PORT`
`uvicorn app.main:app --host 0.0.0.0 --port $PORT`. Uvicorn's default host is
localhost, which Render's proxy cannot reach, and the port is injected per
deploy so hardcoding it would break on the next one.

### `PYTHON_VERSION` pinned to 3.12.7 on Render
The same version used locally. `requirements.txt` pins direct dependencies only
and lets the resolver choose transitive versions per platform, so matching the
interpreter is what keeps local and deployed resolution comparable. It also
avoids Render silently moving to a newer default Python between deploys.

### Singapore region, accepted cross-region hop
Render in Singapore, Supabase in Tokyo. Every database round trip crosses that
distance. Immaterial for a few queries per request; recorded so a future latency
question has an answer that is not a code hunt.

### `GEMINI_MODEL` deferred to P3, not P2
Earlier notes said P2. Corrected: P2 is authentication and CRUD, and the Gemini
client first exists in P3, which is where the model constant belongs.

### Re-running `001_schema.sql` fails, as designed
Observed in practice: a second run returns `ERROR: 42P07: relation
"applications" already exists`. That is the intended behaviour of plain
`CREATE TABLE` over `IF NOT EXISTS` — a loud failure meaning the schema is
already applied, rather than a silent skip that would hide a changed definition.
Documented in the README so it is not mistaken for a broken setup.

## Expo / React Native Web -> Vite + React

**Decision:** The web client is plain Vite + React, not Expo Web.

**Context:** The assignment is open-theme and mandates no frontend framework.
Expo Web was the original choice recorded in SPEC.md, not a requirement imposed
on the project.

**Rationale:** The deliverable is a reviewable URL. Expo Web and Vite both emit
a static bundle served at one, and the backend contract is framework-agnostic:
it verifies a Supabase JWT over HTTP and has no opinion about the client. Vite
had the shorter and more predictable path to a verified deploy, and a smaller
dependency surface to explain.

**Given up:** The React Native path to native iOS/Android builds. SPEC.md
section 4 already cut native builds as out of scope, so nothing in scope was
lost.

**Unchanged:** The backend, the schema, RLS, and the auth model. The client
still authenticates directly against Supabase Auth and attaches the access
token as a Bearer token; the backend still verifies it locally and forwards it
to Postgres.

**Consequence for email confirmation:** The client sets
`detectSessionInUrl: true` and PKCE, so the signup flow works whether email
confirmation is enabled or disabled in Supabase. With confirmation enabled, the
confirmation link returns to the app with a `code` parameter that supabase-js
exchanges for a session. Both the local dev origin and the deployed origin must
therefore be listed as redirect URLs in the Supabase dashboard.
