import { useEffect, useState } from 'react'
import { supabase } from './supabase'
import { checkHealth } from './api'
import Auth from './Auth'
import Dashboard from './Dashboard'

// Supabase appends `code` (success) or `error_description` (expired or reused
// link) to the redirect URL after an email confirmation. This reads the error,
// then strips both from the address bar so a reload cannot replay them.
//
// It must only run AFTER getSession() has resolved: supabase-js exchanges the
// `code` for a session during client initialisation, and removing the
// parameter before that exchange would break confirmation entirely.
function readAndClearAuthParams() {
  const url = new URL(window.location.href)
  const description = url.searchParams.get('error_description')
  let changed = false

  for (const key of ['code', 'error', 'error_code', 'error_description']) {
    if (url.searchParams.has(key)) {
      url.searchParams.delete(key)
      changed = true
    }
  }

  if (changed) {
    window.history.replaceState({}, '', url.pathname + url.search + url.hash)
  }

  return description
}

export default function App() {
  const [session, setSession] = useState(null)
  const [authReady, setAuthReady] = useState(false)
  const [backend, setBackend] = useState('checking')
  const [authError, setAuthError] = useState(null)
  const [signingOut, setSigningOut] = useState(false)

  useEffect(() => {
    let cancelled = false

    // Read the session supabase-js restored from localStorage, or exchanged
    // from a confirmation link.
    supabase.auth
      .getSession()
      .then(({ data, error }) => {
        if (cancelled) return
        if (error) setAuthError(error.message)
        setSession(data.session)
      })
      .catch((caught) => {
        if (cancelled) return
        setAuthError(
          caught instanceof Error ? caught.message : 'Could not read the stored session.'
        )
      })
      .finally(() => {
        if (cancelled) return
        const linkError = readAndClearAuthParams()
        if (linkError) setAuthError(linkError)
        // Set last and unconditionally, so a failure here still renders the
        // login form instead of an endless loading state.
        setAuthReady(true)
      })

    // Then keep the session in sync for login, logout and token refresh.
    const { data } = supabase.auth.onAuthStateChange((_event, nextSession) => {
      setSession(nextSession)
    })

    return () => {
      cancelled = true
      data.subscription.unsubscribe()
    }
  }, [])

  useEffect(() => {
    let cancelled = false

    checkHealth()
      .then(() => {
        if (!cancelled) setBackend('ok')
      })
      .catch(() => {
        if (!cancelled) setBackend('down')
      })

    return () => {
      cancelled = true
    }
  }, [])

  async function handleLogout() {
    setAuthError(null)
    setSigningOut(true)

    try {
      const { error } = await supabase.auth.signOut()
      if (error) {
        setAuthError(
          'Could not confirm log out with the server: ' +
            error.message +
            '. If you are still signed in, reload the page and try again.'
        )
      }
    } catch (caught) {
      setAuthError(
        (caught instanceof Error ? caught.message : 'Log out failed') +
          '. If you are still signed in, reload the page and try again.'
      )
    } finally {
      setSigningOut(false)
    }
  }

  if (!authReady) {
    return <div className="center muted">Loading...</div>
  }

  if (!session) {
    return <Auth backend={backend} externalError={authError} />
  }

  return (
    <div>
      <header className="topbar">
        <strong>Job Tracker AI</strong>
        <div className="topbar-right">
          <span className="muted email">{session.user.email}</span>
          <button className="secondary" onClick={handleLogout} disabled={signingOut}>
            {signingOut ? 'Logging out...' : 'Log out'}
          </button>
        </div>
      </header>

      {authError && (
        <div className="banner banner-error">
          {authError}
          <button className="link inline" onClick={() => setAuthError(null)}>
            Dismiss
          </button>
        </div>
      )}

      <BackendBanner state={backend} />

      <main className="container">
        <Dashboard />
      </main>
    </div>
  )
}

function BackendBanner({ state }) {
  if (state === 'ok') return null

  return (
    <div className={state === 'down' ? 'banner banner-error' : 'banner'}>
      {state === 'checking'
        ? 'Waking up the server. On the free tier this can take up to 50 seconds.'
        : 'Cannot reach the API. It may still be waking up, or the API URL is wrong.'}
    </div>
  )
}
