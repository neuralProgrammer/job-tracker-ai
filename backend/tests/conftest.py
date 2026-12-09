"""Shared test setup.

app.main builds Settings at import time, so the environment has to be populated
before any test module imports the app. pytest imports conftest.py before test
modules, which makes this the right place for it.

Values are obviously fake. os.environ takes precedence over the .env file in
pydantic-settings, so a developer's local .env cannot change what these tests
see -- the suite is the same on every machine and in CI.
"""

import os

os.environ["SUPABASE_URL"] = "https://examplerefonly.supabase.co"
os.environ["SUPABASE_PUBLISHABLE_KEY"] = "sb_publishable_fake_for_tests"
os.environ["GEMINI_API_KEY"] = "fake_gemini_key_for_tests"
os.environ["ALLOWED_ORIGINS"] = "http://localhost:8081,https://allowed.example"
