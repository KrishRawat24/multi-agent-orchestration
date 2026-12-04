"""
app/config.py — single place for all settings.

Every module reads configuration from here instead of calling os.getenv()
directly, so a missing or placeholder value produces one clear error
message instead of a confusing crash deep inside a library.

Helper commands:
    python -m app.config init    # create .env from .env.example with a fresh API_KEY
    python -m app.config check   # show which settings are set / missing (never prints secrets)
"""
from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Values copied straight from .env.example count as "not set".
_PLACEHOLDERS = {
    "",
    "your_ollama_cloud_key_here",
    "change-me",
    "changeme",
    "generate-a-long-random-string",
}


class ConfigError(RuntimeError):
    """Raised when a required setting is missing or invalid."""


def _get(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    return value if value else default


def _is_set(value: str | None) -> bool:
    return value is not None and value.strip().lower() not in _PLACEHOLDERS


def _get_bool(name: str, default: bool = False) -> bool:
    value = _get(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    value = _get(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {value!r}") from exc


def _get_float(name: str, default: float) -> float:
    value = _get(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {value!r}") from exc


def is_local_host(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".localhost")


# ---- LLM (Ollama Cloud by default) -----------------------------------------
OLLAMA_HOST: str = _get("OLLAMA_HOST", "https://ollama.com")
OLLAMA_MODEL: str = _get("OLLAMA_MODEL", "gpt-oss:120b")
OLLAMA_API_KEY: str | None = _get("OLLAMA_API_KEY")

# ---- Embeddings (local Ollama by default) ----------------------------------
OLLAMA_EMBED_HOST: str = _get("OLLAMA_EMBED_HOST", "http://127.0.0.1:11434")
OLLAMA_EMBED_MODEL: str = _get("OLLAMA_EMBED_MODEL", "embeddinggemma")
EMBED_DIM: int = _get_int("EMBED_DIM", 768)  # embeddinggemma = 768

# ---- Database / API ---------------------------------------------------------
DATABASE_URL: str | None = _get("DATABASE_URL")
API_BASE: str = _get("API_BASE", "http://127.0.0.1:8000").rstrip("/")
API_KEY: str | None = _get("API_KEY")
API_TIMEOUT_SECONDS: float = _get_float("API_TIMEOUT_SECONDS", 15.0)

# ---- Behaviour --------------------------------------------------------------
AGENT_VERBOSE: bool = _get_bool("AGENT_VERBOSE", False)
ROUTER_LLM_FALLBACK: bool = _get_bool("ROUTER_LLM_FALLBACK", False)
CACHE_THRESHOLD: float = _get_float("CACHE_THRESHOLD", 0.92)
CACHE_TTL_SECONDS: int = _get_int("CACHE_TTL_SECONDS", 3600)
CACHE_MAX_ENTRIES: int = _get_int("CACHE_MAX_ENTRIES", 500)
PENDING_BOOKING_TTL_SECONDS: int = _get_int("PENDING_BOOKING_TTL_SECONDS", 900)
MAX_MESSAGE_CHARS: int = _get_int("MAX_MESSAGE_CHARS", 2000)


# ---- Validators (called lazily, only by the code that needs the value) -----
def require_database_url() -> str:
    if not _is_set(DATABASE_URL):
        raise ConfigError(
            "DATABASE_URL is not set. Add it to .env, e.g.\n"
            "  DATABASE_URL=postgresql://postgres:<password>@localhost:5432/travel"
        )
    return DATABASE_URL  # type: ignore[return-value]


def require_api_key() -> str:
    if not _is_set(API_KEY):
        raise ConfigError(
            "API_KEY is not set. Run `python -m app.config init` to generate one, "
            "or put a long random string in .env as API_KEY=..."
        )
    if len(API_KEY) < 16:  # type: ignore[arg-type]
        raise ConfigError("API_KEY is too short; use at least 16 random characters.")
    return API_KEY  # type: ignore[return-value]


def ollama_auth_headers(host: str) -> dict[str, str]:
    """Auth header for Ollama Cloud. Local Ollama needs none."""
    if is_local_host(host):
        return {}
    if not _is_set(OLLAMA_API_KEY):
        raise ConfigError(
            f"OLLAMA_API_KEY is not set but {host} is a cloud host. "
            "Create a key at https://ollama.com/settings/keys and add it to .env."
        )
    return {"Authorization": f"Bearer {OLLAMA_API_KEY}"}


# ---- CLI helpers ------------------------------------------------------------
def _init_env() -> None:
    env_path = PROJECT_ROOT / ".env"
    example = PROJECT_ROOT / ".env.example"
    if env_path.exists():
        print(".env already exists - not overwriting it.")
        return
    text = example.read_text()
    text = text.replace("API_KEY=generate-a-long-random-string",
                        f"API_KEY={secrets.token_urlsafe(32)}")
    env_path.write_text(text)
    try:
        env_path.chmod(0o600)
    except OSError:
        pass
    print("Created .env with a fresh API_KEY. Now fill in OLLAMA_API_KEY and DATABASE_URL.")


def _check() -> int:
    rows = [
        ("DATABASE_URL", _is_set(DATABASE_URL), "required by API + chat"),
        ("API_KEY", _is_set(API_KEY) and len(API_KEY or "") >= 16, "required by API + chat"),
        ("OLLAMA_API_KEY",
         _is_set(OLLAMA_API_KEY) or is_local_host(OLLAMA_HOST),
         f"required for {OLLAMA_HOST}"),
    ]
    ok = True
    for name, good, why in rows:
        ok &= good
        print(f"  [{'ok' if good else 'MISSING'}] {name:<15} ({why})")
    print(f"  LLM model: {OLLAMA_MODEL} @ {OLLAMA_HOST}")
    print(f"  Embeddings: {OLLAMA_EMBED_MODEL} ({EMBED_DIM} dims) @ {OLLAMA_EMBED_HOST}")
    print(f"  API: {API_BASE}")
    return 0 if ok else 1


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "check"
    if command == "init":
        _init_env()
    elif command == "check":
        sys.exit(_check())
    else:
        print("usage: python -m app.config [init|check]")
        sys.exit(2)
