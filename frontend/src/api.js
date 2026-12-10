import { supabase } from './supabase'

const BASE_URL = import.meta.env.VITE_API_BASE_URL

if (!BASE_URL) {
  throw new Error('Missing VITE_API_BASE_URL. Copy .env.example to .env.local and fill it in.')
}

// The five values the backend's CHECK constraint allows. Kept here so the
// contract lives in one file.
export const STATUSES = ['saved', 'applied', 'interview', 'offer', 'rejected']

// getSession() reads the stored session and refreshes it first if it has
// expired, so this returns a token the backend should still accept.
export async function getAccessToken() {
  const { data, error } = await supabase.auth.getSession()
  if (error) throw error
  return data.session ? data.session.access_token : null
}

// fetch() with the current Supabase access token attached as a Bearer token.
export async function authFetch(path, options = {}) {
  const token = await getAccessToken()
  if (!token) throw new Error('Not signed in')

  // The Headers API is used rather than object spreading because header names
  // are case-insensitive while object keys are not: spreading an object that
  // already held `authorization` next to our `Authorization` would produce two
  // conflicting entries. Headers() normalises the name and keeps one value.
  const headers = new Headers(options.headers || {})

  if (options.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }

  // Set last so a caller cannot accidentally override the token.
  headers.set('Authorization', `Bearer ${token}`)

  const response = await fetch(BASE_URL + path, { ...options, headers })

  // The backend rejected the token. Clear the local session so the UI returns
  // to the login form instead of retrying with a token it will not accept.
  //
  // Note: 401 is not documented in the API's OpenAPI responses. This branch
  // rests on observed behaviour, not on the published contract.
  if (response.status === 401) {
    await supabase.auth.signOut()
    throw new Error('Session expired. Please log in again.')
  }

  return response
}

// Liveness probe. No auth, no database, no Gemini call. Used to show the
// Render free-tier cold-start state.
export async function checkHealth() {
  const response = await fetch(BASE_URL + '/health')
  if (!response.ok) throw new Error('Health check failed: ' + response.status)
  return response.json()
}

// ---------------------------------------------------------------------------
// Centralised error handling
// ---------------------------------------------------------------------------

// Pulls a human-readable string out of a FastAPI error body if there is one.
// 422 bodies are {detail: [{loc, msg, type}]}; other statuses are documented
// with prose only and carry no schema at all, so this may well find nothing.
async function readDetail(response) {
  try {
    const body = await response.json()
    const detail = body ? body.detail : null

    if (typeof detail === 'string') return detail

    if (Array.isArray(detail)) {
      return detail
        .map((item) => {
          const field = Array.isArray(item.loc) ? item.loc[item.loc.length - 1] : null
          return field ? `${field}: ${item.msg}` : item.msg
        })
        .filter(Boolean)
        .join('; ')
    }

    return null
  } catch {
    // No body, or not JSON. Not an error in itself.
    return null
  }
}

// Turns a failed response into a message worth showing a user. Branches on the
// status code first, because the contract specifies status codes but not error
// body shapes; the body is only ever used opportunistically.
export async function describeError(response, fallback = 'Request failed') {
  const detail = await readDetail(response)

  switch (response.status) {
    case 400:
      return detail || 'The request was rejected.'
    case 404:
      return 'Not found. It may already have been deleted.'
    case 422:
      return detail || 'Some fields are invalid.'
    case 429:
      return detail || "Today's AI allowance is spent. The tracker still works without it."
    case 503:
      return detail || 'The AI service is unavailable right now. The tracker still works.'
    default:
      return detail || `${fallback} (HTTP ${response.status})`
  }
}

// ---------------------------------------------------------------------------
// Applications
// ---------------------------------------------------------------------------
// Every call below is scoped to the signed-in user by the backend: the access
// token is forwarded to Postgres and row-level security does the filtering.
// The client never sends a user_id, and never filters by owner itself.

// Returns the caller's applications, newest touched first (the server sorts;
// the client must not re-sort). Pass a status to filter server-side via the
// documented ?status= parameter.
export async function listApplications(status) {
  const query = status ? `?status=${encodeURIComponent(status)}` : ''
  const response = await authFetch('/api/applications' + query)

  if (!response.ok) {
    throw new Error(await describeError(response, 'Could not load applications'))
  }

  return response.json()
}

// Creates an application. The backend answers 201 with the stored row,
// including the defaulted status and both timestamps.
export async function createApplication(fields) {
  const response = await authFetch('/api/applications', {
    method: 'POST',
    body: JSON.stringify(fields),
  })

  if (!response.ok) {
    throw new Error(await describeError(response, 'Could not save the application'))
  }

  return response.json()
}

// Partial update, including a status change. Moves the row to the top of the
// list server-side, which is why callers reload rather than patching state.
export async function updateApplication(id, fields) {
  const response = await authFetch(`/api/applications/${id}`, {
    method: 'PATCH',
    body: JSON.stringify(fields),
  })

  if (!response.ok) {
    throw new Error(await describeError(response, 'Could not update the application'))
  }

  return response.json()
}

// Deletes an application. The backend answers 204 with no body, so there is
// nothing to parse and nothing is returned.
export async function deleteApplication(id) {
  const response = await authFetch(`/api/applications/${id}`, { method: 'DELETE' })

  if (!response.ok) {
    throw new Error(await describeError(response, 'Could not delete the application'))
  }
}
