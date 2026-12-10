"""The Job Tracker backend package.

Deliberately empty of code. It exists so that `app` is a regular package with
one unambiguous location, rather than the implicit namespace package Python
would otherwise assemble (PEP 420) from every directory called `app` on
sys.path. The imports worked without this file; the risk it removes is a second
`app/` directory silently merging into this one and changing what
`from app.config import ...` resolves to. With the package gaining modules in
P2, that is worth closing now rather than debugging later.

Nothing is re-exported here on purpose: callers import the module they need, so
importing any part of the package does not drag in the rest. That is what keeps
`import app.main` from pulling in a Gemini or Supabase client, which
tests/test_health.py asserts.
"""
