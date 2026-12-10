"""Application configuration.

One Settings class, read from the environment (and a local .env file in
development). Nothing here reaches out to a network or a database; it only
decides what the rest of the app is allowed to talk to.

The field names below are chosen to match the environment variables that
already exist, rather than the other way round: pydantic-settings maps a field
to an upper-cased variable of the same name, so `supabase_publishable_key`
reads SUPABASE_PUBLISHABLE_KEY.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration, validated when it is first constructed.

    Every field without a default is required: constructing Settings with one
    missing raises pydantic.ValidationError naming the variable. main.py builds
    it at import time, so a misconfigured deployment fails at boot rather than
    returning 500s at request time.

    What is NOT here matters as much as what is:

    * SUPABASE_SECRET_KEY has no field. That key bypasses row-level security
      entirely, and this backend never needs to: it forwards the caller's JWT
      so Postgres enforces tenancy per row. Leaving it out of Settings means no
      code path can read it even if the variable is present in the
      environment -- the absence is enforced here, not merely intended.
    * GEMINI_MODEL has no field. See the note at the bottom of this module.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        # extra="ignore" applies to keys found in the .env FILE. Unknown
        # variables in os.environ are never passed to validation at all, so
        # Render's injected PORT and RENDER_* are irrelevant either way --
        # verified, not assumed.
        #
        # It is "ignore" because .env legitimately holds variables this class
        # does not model (GEMINI_MODEL today, and SUPABASE_SECRET_KEY until it
        # is removed). "forbid" would refuse to start until .env contained
        # exactly these four keys. That would be a useful tripwire in
        # development, but it checks only the .env file, so it offers no
        # protection on Render where variables are injected directly.
        # Tolerant here; the discipline lives in keeping .env.example honest.
        extra="ignore",
    )

    # Supabase project URL, e.g. https://examplerefonly.supabase.co
    # The JWT issuer and the JWKS URL are both derived from this in P2, so the
    # project identity has exactly one source of truth.
    supabase_url: str

    # Publishable key (the key formerly called "anon"). Used in P2 to build a
    # per-request Supabase client that carries the caller's JWT, so Postgres
    # enforces tenancy. Safe to ship to a browser by design; still
    # configuration rather than a literal, because it differs per project.
    supabase_publishable_key: str

    # Gemini Flash Lite key.
    gemini_api_key: str

    # Comma-separated browser origins permitted to call this API, e.g.
    # "http://localhost:8081,https://example-frontend.onrender.com"
    #
    # Typed str rather than list[str] deliberately. pydantic-settings parses a
    # list-typed field from the environment as JSON, so ALLOWED_ORIGINS=a,b
    # would fail and the env file would have to contain '["a","b"]' instead.
    # Accepting a string and splitting it keeps the env file readable and the
    # failure mode obvious. Defaulted to the Expo web dev server so a fresh
    # clone runs without setting it.
    allowed_origins: str = "http://localhost:8081"

    @property
    def allowed_origins_list(self) -> list[str]:
        """allowed_origins split into the list CORSMiddleware expects.

        Blank entries are dropped, so a trailing comma is harmless.
        """
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]

    @property
    def jwt_issuer(self) -> str:
        """The `iss` claim every Supabase access token for this project carries.

        Derived from supabase_url rather than configured separately, so the
        project identity has one source of truth and the two cannot drift. The
        value was confirmed against a real login token before being pinned:
        `<project url>/auth/v1`.

        rstrip("/") is load-bearing. A SUPABASE_URL with a trailing slash would
        otherwise produce ".../auth/v1" with a doubled separator, which matches
        no token's issuer and would reject every request with a 401 that looks
        like a signing problem rather than a typo in an env var.
        """
        return f"{self.supabase_url.rstrip('/')}/auth/v1"

    @property
    def jwks_url(self) -> str:
        """Where this project publishes the public half of its signing keys.

        Built from jwt_issuer, not from supabase_url again, so the issuer this
        app validates against and the endpoint it fetches keys from are the same
        host by construction.
        """
        return f"{self.jwt_issuer}/.well-known/jwks.json"


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide Settings, constructing it on first call.

    Cached so the env file is read once rather than per request. A function
    rather than a module-level instance so a test can call
    get_settings.cache_clear() and build Settings with different values.
    """
    return Settings()


# On GEMINI_MODEL
# ---------------
# Not a setting. Nothing in this component calls Gemini, so adding the field now
# would create configuration with no reader and no test.
#
# When the Gemini client is written in P2 the model identifier belongs in that
# module as a constant, for the same reason ES256 and the "authenticated"
# audience are constants: the spec commits to Flash Lite only -- one model, one
# client, no routing -- so the value is a property of the design rather than
# something that varies per deployment, and an env var that is never varied is
# just a less readable constant. Pinning it in code also means a misconfigured
# environment cannot silently point the app at a 20-requests-per-day model and
# exhaust the quota.
#
# The exact identifier must be the one your key was verified against, not one
# written from memory.
