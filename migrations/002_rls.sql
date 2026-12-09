-- 002_rls.sql
-- Row-level security, table privileges and policies for the three app tables.
-- Apply after 001_schema.sql.
--
-- Unlike 001, this file is re-runnable: every statement is either naturally
-- idempotent (ENABLE ROW LEVEL SECURITY, REVOKE, GRANT) or guarded
-- (DROP POLICY IF EXISTS before CREATE POLICY). Policies have no
-- CREATE OR REPLACE form, which is why the drop-then-create pattern is used.
--
-- Section order is deliberate: enable RLS, revoke everything, grant the
-- minimum, then create policies. At no point does a table hold privileges
-- without row security being on.

-- ===========================================================================
-- 1. Row-level security
-- ===========================================================================
-- Already on: this project has RLS auto-enable switched on, so 001 produced
-- tables with row security enabled and no policies, which denies every row to
-- every non-superuser role. Stated explicitly anyway so this file stands on its
-- own when restoring into a project where that setting is off.
alter table public.applications  enable row level security;
alter table public.ai_calls      enable row level security;
alter table public.conversations enable row level security;

-- ===========================================================================
-- 2. Revoke the platform's automatic grants
-- ===========================================================================
-- Supabase granted anon and authenticated privileges on these tables at
-- creation time. We do not assume a clean slate: strip everything first, then
-- grant back only what each endpoint needs.
--
-- REVOKE ALL covers SELECT, INSERT, UPDATE, DELETE, TRUNCATE, REFERENCES and
-- TRIGGER. The last three are never granted back; see section 3.
--
-- service_role is deliberately untouched. The backend holds no service-role
-- key, so it is unreachable from our deployment; it bypasses RLS by design in
-- any case; and the platform may rely on it internally.
revoke all on table public.applications  from anon, authenticated;
revoke all on table public.ai_calls      from anon, authenticated;
revoke all on table public.conversations from anon, authenticated;

-- No sequence privileges to manage: every primary key is a uuid default rather
-- than serial, so this schema owns no sequences.

-- ===========================================================================
-- 3. Grant the minimum each table needs
-- ===========================================================================
-- anon receives nothing at all. Every endpoint except /health requires a JWT,
-- and /health touches no table. Sign-up and login live in the auth schema, not
-- here, so anon needs no privilege in public.
--
-- TRUNCATE is never granted. It is not subject to row-level security: policies
-- apply per row, and TRUNCATE has no per-row step for them to filter. Granting
-- it to authenticated would let any logged-in user wipe every user's rows,
-- straight past the only tenancy boundary this product has. It also fires no
-- row triggers. DELETE ... WHERE is the policy-filtered, per-row alternative,
-- and is the only removal path the API needs.
--
-- REFERENCES is never granted. Foreign-key validation also bypasses RLS,
-- because integrity checks run as a system-level check rather than as a user
-- query. A role that can point an FK at these tables can therefore (a) test
-- whether a given id exists, with no SELECT privilege and no policy consulted,
-- and (b) block another user's row from ever being deleted by referencing it.
-- Not exploitable today, since authenticated lacks CREATE on schema public,
-- which is exactly the point: it is privilege with no purpose that would go
-- live the moment that changed. TRIGGER is withheld for the same reason.

-- applications: full CRUD, stories 2 to 5.
grant select, insert, update, delete on table public.applications to authenticated;

-- ai_calls: append and read only.
-- This table IS the rate limiter -- the daily quota check and /api/ai/usage
-- both work by counting its rows. DELETE would let a user clear today's rows
-- and reset their own quota; UPDATE would let them flip ok or kind and corrupt
-- the count. Withholding both is what makes the limit enforceable at all.
grant select, insert on table public.ai_calls to authenticated;

-- conversations: append and read only. Copilot history is a record, not a
-- document, so it is not rewritable. Trade-off accepted: there is also no way
-- for a user to clear their own history, which no story asks for.
grant select, insert on table public.conversations to authenticated;

-- ===========================================================================
-- 4. Policies, one per operation
-- ===========================================================================
-- Per-operation rather than a single FOR ALL policy per table. A FOR ALL policy
-- would already permit any operation whose privilege later appeared, and this
-- project has been observed granting privileges nobody asked for. With
-- per-operation policies a stray grant is not sufficient on its own: the
-- matching policy has to exist as well. Two independent gates, kept independent.
--
-- Every policy is scoped TO authenticated rather than left at the default of
-- PUBLIC, so anon is excluded at the policy layer too, not only by its now
-- empty grants.
--
-- USING filters which existing rows a statement may see or affect. WITH CHECK
-- validates the row a statement is trying to write. INSERT takes WITH CHECK
-- only (there is no existing row to filter). UPDATE needs both: USING decides
-- which rows may be updated, WITH CHECK decides what they are allowed to
-- become, and that second half is what stops a row being reassigned to another
-- user_id.
--
-- auth.uid() reads the sub claim out of the forwarded JWT. Written plainly
-- rather than as (select auth.uid()): the subquery form lets the planner
-- evaluate it once per statement instead of once per row, which is worth having
-- at thousands of rows and is noise at the tens this product holds.

-- --- applications -----------------------------------------------------------
drop policy if exists applications_select_own on public.applications;
create policy applications_select_own on public.applications
  for select to authenticated
  using (auth.uid() = user_id);

drop policy if exists applications_insert_own on public.applications;
create policy applications_insert_own on public.applications
  for insert to authenticated
  with check (auth.uid() = user_id);

drop policy if exists applications_update_own on public.applications;
create policy applications_update_own on public.applications
  for update to authenticated
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

drop policy if exists applications_delete_own on public.applications;
create policy applications_delete_own on public.applications
  for delete to authenticated
  using (auth.uid() = user_id);

-- --- ai_calls ---------------------------------------------------------------
drop policy if exists ai_calls_select_own on public.ai_calls;
create policy ai_calls_select_own on public.ai_calls
  for select to authenticated
  using (auth.uid() = user_id);

drop policy if exists ai_calls_insert_own on public.ai_calls;
create policy ai_calls_insert_own on public.ai_calls
  for insert to authenticated
  with check (auth.uid() = user_id);

-- --- conversations ----------------------------------------------------------
drop policy if exists conversations_select_own on public.conversations;
create policy conversations_select_own on public.conversations
  for select to authenticated
  using (auth.uid() = user_id);

drop policy if exists conversations_insert_own on public.conversations;
create policy conversations_insert_own on public.conversations
  for insert to authenticated
  with check (auth.uid() = user_id);
