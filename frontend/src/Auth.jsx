import { useState } from 'react'
import { supabase } from './supabase'

export default function Auth({ backend, externalError }) {
  const [mode, setMode] = useState('login')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [notice, setNotice] = useState(null)

  async function handleSubmit(event) {
    event.preventDefault()
    setError(null)
    setNotice(null)
    setBusy(true)

    try {
      if (mode === 'signup') {
        const { data, error: signUpError } = await supabase.auth.signUp({
          email: email.trim(),
          password,
          // Where Supabase should send the user back to after they open the
          // confirmation link. Using the current origin means the same build
          // works locally and in production, but BOTH origins must be listed
          // as redirect URLs in the Supabase dashboard.
          options: { emailRedirectTo: window.location.origin },
        })

        if (signUpError) {
          setError(signUpError.message)
          return
        }

        if (data.session) {
          // Email confirmation is DISABLED: signUp returned a session, and
          // onAuthStateChange in App swaps this screen out. Nothing to show.
          return
        }

        // No session means email confirmation is ENABLED and Supabase is
        // holding the account until the address is confirmed.
        //
        // Supabase deliberately returns this same shape for an address that is
        // already registered (data.user is present but data.user.identities is
        // empty) so that the signup form cannot be used to discover which
        // addresses have accounts. This message preserves that property by not
        // telling the user which of the two cases they are in.
        setNotice(
          'Check your inbox and open the confirmation link. ' +
            'If you already have an account, log in instead.'
        )
        return
      }

      const { error: signInError } = await supabase.auth.signInWithPassword({
        email: email.trim(),
        password,
      })

      if (signInError) {
        // Covers wrong credentials and, when confirmation is enabled, the
        // "email not confirmed" case, which Supabase reports here.
        setError(signInError.message)
        return
      }
    } catch (caught) {
      // supabase-js returns most failures in `error`, but a dropped
      // connection, a DNS failure or a blocked request throws. Without this
      // branch the catch would escape and the form would stay disabled.
      setError(
        caught instanceof Error ? caught.message : 'Network error. Please try again.'
      )
    } finally {
      // Runs on every path, including the early returns above, so the submit
      // button can never be left permanently busy.
      setBusy(false)
    }
  }

  function switchMode() {
    setMode(mode === 'login' ? 'signup' : 'login')
    setError(null)
    setNotice(null)
  }

  return (
    <div className="center">
      <form className="card auth" onSubmit={handleSubmit}>
        <h1>Job Tracker AI</h1>
        <p className="muted small">
          {mode === 'login' ? 'Log in to your tracker.' : 'Create an account.'}
        </p>

        <label htmlFor="email">Email</label>
        <input
          id="email"
          type="email"
          autoComplete="email"
          required
          disabled={busy}
          value={email}
          onChange={(event) => setEmail(event.target.value)}
        />

        <label htmlFor="password">Password</label>
        <input
          id="password"
          type="password"
          autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
          required
          minLength={6}
          disabled={busy}
          value={password}
          onChange={(event) => setPassword(event.target.value)}
        />

        {externalError && <p className="error">{externalError}</p>}
        {error && <p className="error">{error}</p>}
        {notice && <p className="notice">{notice}</p>}

        <button type="submit" disabled={busy}>
          {busy ? 'Working...' : mode === 'login' ? 'Log in' : 'Sign up'}
        </button>

        <button type="button" className="link" onClick={switchMode} disabled={busy}>
          {mode === 'login' ? 'Need an account? Sign up' : 'Have an account? Log in'}
        </button>

        {backend === 'checking' && <p className="muted small">Waking up the server...</p>}
      </form>
    </div>
  )
}
