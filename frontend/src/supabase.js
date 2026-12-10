import { createClient } from '@supabase/supabase-js'

const url = import.meta.env.VITE_SUPABASE_URL
const publishableKey = import.meta.env.VITE_SUPABASE_PUBLISHABLE_KEY

// Fail at startup with a readable message rather than at the first auth call.
if (!url || !publishableKey) {
  throw new Error(
    'Missing VITE_SUPABASE_URL or VITE_SUPABASE_PUBLISHABLE_KEY. ' +
      'Copy .env.example to .env.local and fill both in.'
  )
}

export const supabase = createClient(url, publishableKey, {
  auth: {
    // Keep the session in localStorage so a reload stays signed in.
    persistSession: true,

    // Refresh the access token before it expires, so a long-lived tab keeps
    // sending a token the backend will accept.
    autoRefreshToken: true,

    // Must stay true. When email confirmation is ENABLED in Supabase, the
    // confirmation link returns the user to this app with a `code` query
    // parameter, and this option is what exchanges that code for a session.
    // Setting it false would leave a user who has just confirmed their email
    // staring at the login form. When confirmation is DISABLED nothing arrives
    // in the URL and this option simply never fires, so true is correct for
    // both configurations.
    detectSessionInUrl: true,

    // PKCE is the supabase-js default for the browser; stated explicitly
    // because it is what makes the `code` exchange above safe. Trade-off: the
    // code verifier lives in the localStorage of the browser that started the
    // signup, so a confirmation link opened in a DIFFERENT browser cannot
    // complete the exchange and the user must log in with their password.
    flowType: 'pkce',
  },
})
