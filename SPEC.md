# Job Tracker with AI Copilot — Spec

**Status:** P0 complete. Scope frozen.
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

Build order is story order. **Deploy to Render after story 5**, so the worst case is a working deployed CRUD tracker rather than a broken URL.

### Design rules that follow from the stories

- Story 6 pre-fills a form the user confirms. Extraction never saves silently.
- Extraction output is cached on the row. Re-opening an application costs zero Gemini calls.
- Every AI path degrades to a working manual path. AI down → the tracker still works.
- Self-imposed cap of 20 copilot questions per user per day, enforced in our own code so the failure is a friendly message rather than a provider 429.

---

## 2. Data model

Four tables. RLS enabled on all three app tables with `auth.uid() = user_id`, and `user_id` defaults to `auth.uid()` on insert so a client cannot claim another user's ID.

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

`id` · `user_id` · `kind` (`'extract'` | `'ask'`) · `prompt_chars` int · `ok` boolean · `error` text · `created_at` timestamptz

Does double duty. Counting today's rows for a user **is** the rate limiter — no separate counter, no upsert race. Also the debugging surface when a reviewer says the AI did not work. Stores `prompt_chars`, not the prompt, to keep user text in one place only.

### `conversations`

`id` · `user_id` · `question` text · `answer` text · `created_at` timestamptz

Copilot history. Lets a reviewer read past answers without spending quota.

### Indexes

Exactly two, matching the only two access patterns: `applications(user_id, status)` and `ai_calls(user_id, created_at desc)`.

No `profiles` table — `auth.users` already holds the email and there are no profile fields.

---

## 3. Endpoints

No auth endpoints. The Expo client authenticates **directly against Supabase Auth** and attaches the JWT; the backend never sees a password and holds no session state.

Every endpoint below requires `Authorization: Bearer <jwt>` except `/health`.

### Token verification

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
| `SUPABASE_ANON_KEY` | Publishable key used to build a per-request client that carries the caller's JWT. |
| `GEMINI_API_KEY` | Flash Lite. |

Deliberately absent: **no `SUPABASE_JWT_SECRET`** (asymmetric signing means there is nothing to hold) and **no service-role key** (RLS is enforced via the caller's JWT, so the backend never needs to bypass it). Two secrets we do not possess are two secrets that cannot leak.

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
- `/health` is load-bearing. Render free sleeps after 15 idle minutes and a cold start runs 30–50s; the frontend fires `/health` on load and shows a waking state. No self-pinging timer — that abuses the free tier.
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
- **Unknown-`kid` JWKS fetch amplification.** A known weakness in PyJWT's JWKS client: unknown key IDs can drive repeated outbound fetches, with CVEs filed through 2026 for incomplete fixes. Mitigation here is to pin a current PyJWT (>= 2.15.x, which adds a refetch cooldown) and accept the residual risk. A negative cache of recently rejected `kid` values would close it properly and is out of scope at this timescale.

### Testing

One small test file covering the two riskiest pure functions: extraction response parsing, including the malformed-JSON path, and the rate-limit counter.

---

## 6. Model and quota constraints

Gemini **Flash Lite only** — one model, one env var, one client, no routing. Flash-class models at 20 RPD are unusable for a reviewed demo; Flash Lite's 500 RPD is the only workable budget.

Quota is spent on *creating*, not *viewing*: extraction runs once per application and is cached; `/ai/conversations` and `/ai/usage` cost nothing.
