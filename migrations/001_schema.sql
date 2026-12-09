-- 001_schema.sql
-- Job Tracker with AI Copilot: tables, updated_at trigger, indexes.
--
-- Apply order: 001_schema.sql, then 002_rls.sql.
-- Written to run once against an empty project. A second run fails loudly on
-- the first CREATE TABLE, which is intentional: a failure means the database is
-- not in the state you assumed.
--
-- No RLS, policies or grants in this file; 002_rls.sql owns access control.
--
-- This project DOES auto-grant privileges on new tables to anon and
-- authenticated, and DOES auto-enable RLS. (An earlier version of this comment
-- claimed the opposite about grants. It was wrong; querying
-- information_schema.role_table_grants after applying this file is what caught
-- it.) So the tables leave this migration carrying grants we never asked for,
-- but with row security on and zero policies -- and RLS with no policies denies
-- every row to every non-superuser role whatever its table privileges. That,
-- not an absence of grants, is what keeps them closed until 002 runs, and 002
-- revokes the automatic grants before issuing its own.
--
-- gen_random_uuid() is core Postgres since 13, so no CREATE EXTENSION is needed.

-- ---------------------------------------------------------------------------
-- updated_at maintenance
-- ---------------------------------------------------------------------------
-- Set server-side in a BEFORE UPDATE trigger rather than accepted from the
-- client, so the timestamp cannot be backdated by the caller. Drives story 8
-- (stale applications are visible).
--
-- search_path is pinned to empty to satisfy Supabase's security advisor; the
-- body only calls now(), which lives in pg_catalog and is always in scope.
create or replace function public.set_updated_at()
returns trigger
language plpgsql
set search_path = ''
as $$
begin
  new.updated_at = now();
  return new;
end;
$$;

-- ---------------------------------------------------------------------------
-- applications
-- ---------------------------------------------------------------------------
-- user_id defaults to auth.uid() so a client cannot claim another user's ID on
-- insert. Under a connection with no JWT (the SQL editor, psql) auth.uid() is
-- NULL and the NOT NULL rejects the row: that is the defence working, and it
-- means seed data is created through the API, not through SQL.
--
-- status is text + CHECK rather than an ENUM: the same protection against junk
-- values, but adding a status later is a one-line migration instead of
-- ALTER TYPE.
--
-- "role" is a non-reserved keyword in Postgres and is legal unquoted as a
-- column name, despite looking risky.
create table public.applications (
  id          uuid        primary key default gen_random_uuid(),
  user_id     uuid        not null default auth.uid()
                          references auth.users (id) on delete cascade,
  company     text        not null,
  role        text        not null,
  location    text,
  job_url     text,
  notes       text,
  status      text        not null default 'saved'
                          check (status in ('saved','applied','interview','offer','rejected')),
  -- Pasted job description. Untrusted third-party text: never enters an AI
  -- prompt (see spec section 3, copilot grounding).
  source_text text,
  -- Raw model output, kept as a receipt. The flattened columns above are the
  -- truth; business logic never reads this.
  extracted   jsonb,
  created_at  timestamptz not null default now(),
  updated_at  timestamptz not null default now()
);

create trigger applications_set_updated_at
  before update on public.applications
  for each row execute function public.set_updated_at();

-- Covers the only read pattern: a user's rows, optionally filtered by status.
create index applications_user_id_status_idx
  on public.applications (user_id, status);

-- ---------------------------------------------------------------------------
-- ai_calls
-- ---------------------------------------------------------------------------
-- Append-only audit log, and the rate limiter itself: counting today's rows
-- for a user IS the daily quota check, so there is no separate counter and no
-- upsert race.
--
-- Stores prompt_chars, not the prompt, so user text lives in one place only.
-- No updated_at: rows are never modified, so there is nothing to maintain.
create table public.ai_calls (
  id           uuid        primary key default gen_random_uuid(),
  user_id      uuid        not null default auth.uid()
                           references auth.users (id) on delete cascade,
  kind         text        not null check (kind in ('extract','ask')),
  prompt_chars integer     not null,
  ok           boolean     not null,
  error        text,
  created_at   timestamptz not null default now()
);

-- Supports the daily count per user, newest first.
create index ai_calls_user_id_created_at_idx
  on public.ai_calls (user_id, created_at desc);

-- ---------------------------------------------------------------------------
-- conversations
-- ---------------------------------------------------------------------------
-- Copilot history, so a reviewer can read past answers without spending quota.
-- Append-only, so no updated_at.
--
-- Deliberately unindexed. The primary key does not help a user_id filter, so
-- listing a user's history is a sequential scan. At the tens of rows this
-- product holds, that is cheaper than maintaining an index.
create table public.conversations (
  id         uuid        primary key default gen_random_uuid(),
  user_id    uuid        not null default auth.uid()
                         references auth.users (id) on delete cascade,
  question   text        not null,
  answer     text        not null,
  created_at timestamptz not null default now()
);
