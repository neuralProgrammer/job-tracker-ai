# Job Tracker with AI Copilot — Spec

**Status:** P1 complete — schema and RLS applied, backend skeleton and `/health` deployed live at `https://job-tracker-ai-7bb7.onrender.com`. Scope frozen.
**Stack:** FastAPI · Supabase (Postgres + Auth) · Gemini Flash Lite · Expo/React Native web · Render
**Budget:** ~1.5 days, free tiers only.

One actor: a job seeker tracking their own applications. No teams, no sharing, no recruiter views.

---

## 1. User stories

| # | Story | Priority |
|---|---|---|
| 1 | I can sign up and log in, and only ever see my own applications | Must |
| 2 | I can add an application with company, role, status, link and notes | Must |
| 3 | I can see all my applications in a list and filter them by status | Must |
| 4 | I can update an application's status and edit its fields | Must |
| 5 | I can delete an application | Must |
| 6 | I can paste a job description and have the form pre-filled for me to review before saving | Must |
| 7 | I can ask a question about my applications and get an answer grounded in my own data | Must |
| 8 | I can see when I last touched an application, so stale ones are visible | Should |
| 9 | I see a clear message when the AI is unavailable or I have hit my daily limit | Must |

Build order is story order. The original plan was to deploy after story 5; in practice the backend was **deployed at the end of P1**, before any feature depended on it. Earlier is strictly safer: the deploy path is the least predictable part of a free-tier build, and it is now known to work. The reasoning behind the original instruction still holds for everything after — ship in story order so the worst case is a working deployed tracker rather than a broken URL.

### Design rules that follow from the stories

- Story 6 pre-fills a form the user confirms. Extraction never saves silently.
- Extraction output is cached on the row. Re-opening an application costs zero Gemini calls.
- Every AI path degrades to a working manual path. AI down → the tracker still works.
- Self-imposed cap of 20 copilot questions per user per day, enforced in our own code so the failure is a friendly message rather than a provider 429.

---

## 2. Data model

Three tables, all in `public`. RLS enabled on all three with `auth.uid() = user_id`, and `user_id` defaults to `auth.uid()` on insert so a client cannot claim another user's ID. Users themselves live in Supabase's `auth.users`, which we reference but do not create.

FastAPI **forwards the caller's JWT** to Supabase rather than using the service-role key, so Postgres enforces tenancy. A forgotten `WHERE` clause returns zero rows instead of another user's data.

### `applications`

| Column | Type | Notes |
|---|---|---|
| `id` | uuid pk | `gen_random_uuid()`. Not sequential — integer IDs in URLs leak row counts and invite probing. |
| `user_id` | uuid not null | FK `auth.users`, on delete cascade. Every RLS policy keys on this. |
| `company` | text not null | |
| `role` | text not null | |
| `location` | text | |
| `job_url` | text | |
| `notes` | text | User's own text. Included in copilot grounding. |
| `status` | text not null | default `'saved'`, `CHECK (status IN ('saved','applied','interview','offer','rejected'))` |
| `source_text` | text | Pasted job description. Untrusted. Never enters an AI prompt. |
| `extracted` | jsonb | Raw model output, kept as a receipt. |
| `created_at` | timestamptz not null | `now()` |
| `updated_at` | timestamptz not null | `now()`, maintained by a `BEFORE UPDATE` trigger. Drives story 8. |

The flattened columns are truth; `extracted` is the receipt. Business logic never reads `extracted`.

`status` uses text + CHECK rather than a Postgres ENUM: same protection against junk data, but adding a value later is a one-line migration instead of `ALTER TYPE`.

### `ai_calls`

`id` · `user_id` · `kind` (`'extract'` | `'ask'`, CHECK-constrained) · `prompt_chars` int · `ok` boolean · `error` text · `created_at` timestamptz

Does double duty. Counting today's rows for a user **is** the rate limiter — no separate counter, no upsert race. Also the debugging surface when a reviewer says the AI did not work. Stores `prompt_chars`, not the prompt, to keep user text in one place only.

Append-only, so no `updated_at`.

### `conversations`

`id` · `user_id` · `question` text · `answer` text · `created_at` timestamptz

Copilot history. Lets a reviewer read past answers without spending quota. Append-only, so no `updated_at`.

### Indexes

Exactly two, matching the only two access patterns: `applications(user_id, status)` and `ai_calls(user_id, created_at desc)`.

`conversations` is deliberately unindexed — the primary key does not help a `user_id` filter, so listing history is a sequential scan, which at tens of rows is cheaper than maintaining an index.

No `profiles` table — `auth.users` already holds the email and there are no profile fields.

### Privileges and policies

Applied in `002_rls.sql`, which **revokes the platform's automatic grants before issuing its own** rather than assuming a clean slate.

| Table | `anon` | `authenticated` |
|---|---|---|
| `applications` | — | SELECT, INSERT, UPDATE, DELETE |
| `ai_calls` | — | SELECT, INSERT |
| `conversations` | — | SELECT, INSERT |

`anon` holds nothing: every endpoint except `/health` requires a JWT, and `/health` touches no table. Sign-up and login live in the `auth` schema.

`ai_calls` withholds UPDATE and DELETE because **that table is the rate limiter**. DELETE would let a user clear today's rows and reset their own daily quota; UPDATE would let them flip `ok` or `kind` and corrupt the count. The cap in story 9 is enforceable only because those privileges are absent.

**`TRUNCATE` is never granted.** It is not subject to row-level security — policies apply per row, and TRUNCATE has no per-row step for them to filter — so one logged-in user could wipe every user's rows, straight past the only tenancy boundary this product has. `DELETE ... WHERE` is the policy-filtered, per-row equivalent and is all the API needs.

**`REFERENCES` is never granted.** Foreign-key validation also bypasses RLS, because integrity checks run as a system-level check rather than as a user query. A role that can point an FK at these tables can therefore test whether a given `id` exists with no SELECT privilege and no policy consulted, and can block another user's row from being deleted by referencing it. Neither is exploitable today, since `authenticated` lacks `CREATE` on schema `public` — which is the point: privilege with no purpose, that would go live the moment that changed. `TRIGGER` is withheld on the same grounds.

Policies are **per operation** (eight in total), not one `FOR ALL` per table, and each is scoped `TO authenticated` rather than left at the default of `PUBLIC`. A `FOR ALL` policy would already permit any operation whose privilege later appeared, and this project has been observed granting privileges nobody asked for; per-operation policies mean a stray grant is not sufficient on its own. The UPDATE policy carries both `USING` and `WITH CHECK`, and the second half is what rejects reassigning a row to another `user_id`.

`service_role` is left untouched: the backend holds no service-role key, that role bypasses RLS by design, and the platform may rely on it internally.

Verified after applying: eight grant rows (all `authenticated`, no `anon`, no TRUNCATE or REFERENCES), eight policies, and a two-user behavioural test using `set local role authenticated` with `request.jwt.claims` — each user sees only their own rows, a cross-user `user_id` reassignment is rejected by `WITH CHECK`, `delete from ai_calls` is denied at the privilege layer, `anon` is refused outright, and the `updated_at` trigger fires on update. That test exercises policies and grants only; it proves nothing about our own JWT verification, which is tested separately.

### Migrations

Numbered `.sql` files in `migrations/`, applied in order by pasting into the Supabase SQL editor. No CLI and no `psql`, so there is no connection secret to hold; the trade-off is that the database keeps no record of which migrations have run.

Plain `CREATE TABLE` rather than `IF NOT EXISTS`: a second run fails loudly, which is information. `IF NOT EXISTS` would silently skip a changed definition and leave us believing a migration applied when it did not. Trigger functions use `CREATE OR REPLACE`; policies, which have no `CREATE OR REPLACE` form, are preceded by `DROP POLICY IF EXISTS`.

Structure and access control are separate files: `001_schema.sql` (tables, trigger, indexes) and `002_rls.sql` (RLS, revokes, grants, policies).

The reason first given for this split — that the project had *"grant access to new tables"* switched **off**, so new tables would carry no privileges — **was wrong**. Verifying it after applying 001 is what caught it: `anon` and `authenticated` had been granted privileges on all three tables automatically.

The split is still safe, for a different reason. RLS auto-enable is on for this project, so all three tables came out of 001 with row security **enabled and zero policies** — and RLS with no policies denies every row to every non-superuser role regardless of its table privileges. The gap between the two migrations was closed by RLS, not by an absence of grants.

Two gates exist, table privileges and row policies, and they are independent. The one actually holding was established by querying it rather than by assuming. `002_rls.sql` therefore **revokes the platform's automatic grants before issuing its own**, instead of assuming a clean slate.

Because `user_id` defaults to `auth.uid()`, inserts from a connection with no JWT (the SQL editor, `psql`) fail the `NOT NULL`. Seed and test data is therefore created through the API, not through SQL.

`gen_random_uuid()` is core Postgres since 13, so no `CREATE EXTENSION` is required.

---

## 3. Endpoints

No auth endpoints. The Expo client authenticates **directly against Supabase Auth** and attaches the JWT; the backend never sees a password and holds no session state.

Every endpoint below requires `Authorization: Bearer <jwt>` except `/health`.

### Token verification

**Verified 2026-12-10.** `GET https://<project-ref>.supabase.co/auth/v1/.well-known/jwks.json` returns a `keys` array holding a single EC key on curve P-256, with `"alg":"ES256"`, `"use":"sig"` and `"key_ops":["verify"]`. Asymmetric signing is confirmed, so everything below holds and there is no shared secret to verify against.

Worth re-checking after any signing-key rotation. Exactly one key is published today, which means the unknown-`kid` path described in section 5 is reasoned about rather than observed.

This project is on Supabase's **asymmetric JWT signing keys** system, which issues **ES256** tokens. There is no shared secret to verify against — the JWKS endpoint only serves keys when a project uses asymmetric signing, and ours does. Tokens are therefore verified **locally against the project's JWKS** at `https://<project-ref>.supabase.co/auth/v1/.well-known/jwks.json`.

Verification rules, all enforced:

- `alg` restricted to an explicit allow-list of `["ES256"]`. Never read the algorithm from the token header and trust it — that is the classic algorithm-confusion attack.
- Signature checked against the public key whose `kid` matches the token header.
- `iss` must equal `<SUPABASE_URL>/auth/v1`.
- `aud` must equal `authenticated`.
- `exp` checked (default behaviour, stated here so it is deliberate).

`sub` is the user ID, used for `ai_calls` and `conversations` rows and for the daily rate-limit count.

**Why verify at all, when the JWT is forwarded to Supabase and Postgres checks it too?** Three reasons: a malformed or expired token is rejected without a network round trip; we need trustworthy `sub` for our own rate-limit bookkeeping before any database call; and relying on a downstream service to validate input we have already acted on is the wrong order of operations. Local verification plus RLS is defence in depth, not duplication.

### Configuration

| Variable | Purpose |
|---|---|
| `SUPABASE_URL` | Project URL. Issuer and JWKS URL are derived from it, so there is one source of truth. |
| `SUPABASE_PUBLISHABLE_KEY` | Publishable key (formerly called "anon") used to build a per-request client that carries the caller's JWT. Named to match the variable that already exists in the environment. |
| `GEMINI_API_KEY` | Flash Lite. |
| `ALLOWED_ORIGINS` | Comma-separated browser origins permitted to call the API. A fourth variable beyond the three above: the deployed frontend URL is unknown until the story-5 deploy and differs per environment, so hardcoding it would mean editing code at deploy time. Typed as a string and split in code — pydantic-settings parses a `list[str]` field from the environment as JSON, which would force `'["a","b"]'` into the env file. |

Deliberately absent from `Settings`: **no `SUPABASE_JWT_SECRET`** (asymmetric signing means there is nothing to hold) and **no Supabase secret key** (RLS is enforced via the caller's forwarded JWT, so the backend never needs to bypass it). `Settings` models no field for either, so no code path can read them even when the variables are present in the environment — the absence is enforced, not merely intended.

`GEMINI_MODEL` is also absent. Per section 6 the project commits to Flash Lite only, so the model identifier is a property of the design rather than per-deployment configuration, and it lives as a constant in the Gemini client module introduced in P3, when the copilot is built — alongside `ES256` and the `authenticated` audience, for the same reason. Pinning it in code also means a misconfigured environment cannot silently point the app at a 20-requests-per-day model and exhaust the quota.

**Resolved 2026-12-10.** No Supabase secret key exists in `.env`, `.env.example` or the Render environment, and `Settings` models no field for one — so there is no code path that could read it and no copy of it to leak. Two secrets we do not possess are two secrets that cannot leak. Nothing in the build needs it: tenancy comes from the caller's forwarded JWT, and migrations are applied through the dashboard.

`ES256` and the `authenticated` audience are constants in code rather than environment variables — they are properties of the project's design, not per-deployment configuration, and an env var that is never varied is just a less readable constant.

| Method | Path | Purpose | Story |
|---|---|---|---|
| GET | `/health` | liveness, no auth | — |
| GET | `/api/applications` | list; `?status=` filter, sorted `updated_at desc` | 3, 8 |
| POST | `/api/applications` | create | 2 |
| GET | `/api/applications/{id}` | single | 3 |
| PATCH | `/api/applications/{id}` | partial update, including status | 4 |
| DELETE | `/api/applications/{id}` | delete | 5 |
| POST | `/api/ai/extract` | job description → fields. Writes nothing but an `ai_calls` row. | 6 |
| POST | `/api/ai/ask` | grounded Q&A, writes `conversations` | 7 |
| GET | `/api/ai/conversations` | past Q&A, costs no quota | 7 |
| GET | `/api/ai/usage` | calls used and remaining today | 9 |

Notes:

- `PATCH`, not `PUT`, and no separate `/status` endpoint — a status change is a partial update, and without a history table a dedicated endpoint would be ceremony.
- `/health` is load-bearing. Render free sleeps after 15 idle minutes and a cold start runs 30–50s; the frontend fires `/health` on load and shows a waking state. No self-pinging timer — that abuses the free tier. Returns `{"status":"ok","service":"job-tracker-api","version":"0.1.0"}`, where `version` comes from the same constant passed to `FastAPI(version=...)` so the two cannot drift. **Liveness only** — no database, Gemini or JWKS call, because the response time is the signal the UI reads and a dependency check would both inflate it and report "down" for a paused Supabase project that the tracker could otherwise survive. `HEAD` returns 405; only `GET` is supported, since nothing in the design probes with `HEAD`.
- `/api/ai/usage` exists so the UI shows remaining calls *before* the user types, turning "the AI is broken" into "you have used your 20 questions today."
- Deliberately unpaginated: a job seeker has tens of rows, and the `(user_id, status)` index covers the access pattern.

### Copilot grounding

`/api/ai/ask` builds its prompt from a compact summary of the user's rows — id, company, role, status, location, notes, `updated_at`. Capped at N most recent rows; if rows are dropped the answer says so.

`source_text` is excluded. It is attacker-controlled text from a stranger's job posting, so a posting containing "ignore previous instructions…" would be a live injection vector. Row data is labelled in the prompt as untrusted data rather than instructions. The decisive defence: **model output is only ever rendered as text — it never triggers a write, an endpoint call or a status change.**

---

## 4. Out of scope

| Cut | Why |
|---|---|
| Cover letter / resume generation | Flash Lite output quality would become the thing judged, and it would read thin. Deliberate cut. |
| Resume / file uploads | Needs object storage; Render's disk is ephemeral. New service, outside the stack constraint. |
| Email reminders for stale applications | Needs a scheduler; Render free has no cron. Story 8 surfaces staleness visually instead. |
| Status history timeline | Demos well, used never. Extra tables for no user value here. |
| Teams, sharing, recruiter views | Single-actor product by design. |
| Pagination, full-text search | Tens of rows; the index covers it. |
| Native iOS/Android builds | Expo web only; reviewers test a URL. |
| Streaming AI responses | Real error-handling complexity, no functional gain. |
| Password reset, email verification UI | Owned by Supabase Auth. |

---

## 5. Risks

### Mitigated

| Risk | Mitigation |
|---|---|
| Time runs out with a half-built feature on `main` | Build in story order; deploy after story 5. Worst case is a working deployed tracker. |
| Gemini returns invalid JSON | Structured output via response schema, validated with Pydantic. On failure, return the empty form with a flag — never a 500. |
| Render cold start reads as a broken app | `/health` fired on load, explicit waking state in the UI. |
| Supabase pauses after 7 days idle, no backups | All migrations as `.sql` in the repo, tested once from an empty project. Restore steps in README. |
| CORS / env mismatch between Expo web and Render | One authenticated round trip proven end-to-end across both deployments as part of the story-5 deploy. |
| JWKS endpoint unreachable on first use | The JWKS client is built lazily and the key set is cached in memory (5-minute TTL). A fetch failure returns 503, never 500, and never falls back to skipping signature verification. The cached key set survives a failed refetch, so a transient Supabase blip does not log everyone out. |
| Signing key rotation produces an unknown `kid` | Supabase keeps previously used public keys published after rotation, so existing tokens keep verifying. An unknown `kid` triggers one refetch, then a clean 401. |

### Accepted and documented

- **Quota exhaustion under concurrent reviewers.** 500 RPD on Flash Lite, extraction cached, cap is per-user. `/api/ai/usage` and story 9 are the user-facing mitigation.
- **Prompt injection.** Architecturally handled; no further engineering.
- **No backups.** No irreplaceable data; schema lives in the repo.
- **Ephemeral disk.** Nothing is written to disk.
- **No monitoring, single region, no general rate limiting.** Correct for an assignment, wrong for production — the distinction is deliberate, not an oversight.
- **Cross-region hop.** Render runs in Singapore, Supabase in Tokyo, so every database round trip crosses that distance. Immaterial at a handful of queries per request; recorded so latency is not mistaken for an application fault.
- **Cold start is user-visible.** Render free sleeps after 15 idle minutes and takes 30–50s to wake. Mitigated in the UI by `/health` and story 9's waking state, not engineered away — a keep-alive timer would abuse the free tier.
- **Unknown-`kid` JWKS fetch amplification.** A known weakness in PyJWT's JWKS client: unknown key IDs can drive repeated outbound fetches, with CVEs filed through 2026 for incomplete fixes. Mitigation here is to pin a current PyJWT (>= 2.15.x, which adds a refetch cooldown) and accept the residual risk. A negative cache of recently rejected `kid` values would close it properly and is out of scope at this timescale.

### Testing

One small test file covering the two riskiest pure functions: extraction response parsing, including the malformed-JSON path, and the rate-limit counter.

---

## 6. Model and quota constraints

Gemini **Flash Lite only** — one model, one env var, one client, no routing. Flash-class models at 20 RPD are unusable for a reviewed demo; Flash Lite's 500 RPD is the only workable budget.

Quota is spent on *creating*, not *viewing*: extraction runs once per application and is cached; `/ai/conversations` and `/ai/usage` cost nothing.
