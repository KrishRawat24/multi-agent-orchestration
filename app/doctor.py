"""
app/doctor.py — checks every moving part and says how to fix what's broken.

    python -m app.doctor            # everything, including one tiny LLM call
    python -m app.doctor --no-llm   # skip the Ollama Cloud call

Never prints secrets.
"""
import sys
import time

from app import config

OK, FAIL, WARN = "✅", "❌", "⚠️ "
_results: list[bool] = []


def _report(ok: bool, name: str, detail: str = "", fix: str = "", warn_only: bool = False) -> None:
    icon = OK if ok else (WARN if warn_only else FAIL)
    print(f"{icon} {name}" + (f" - {detail}" if detail else ""))
    if not ok and fix:
        print(f"     fix: {fix}")
    if not warn_only:
        _results.append(ok)


def check_python() -> None:
    v = sys.version_info
    ok = (3, 10) <= (v.major, v.minor) <= (3, 13)
    _report(ok, "Python", f"{v.major}.{v.minor}.{v.micro}",
            "use Python 3.12 (brew install python@3.12) and recreate .venv")


def check_settings() -> bool:
    good = True
    for name, fn in [("DATABASE_URL", config.require_database_url),
                     ("API_KEY", config.require_api_key),
                     ("OLLAMA_API_KEY", lambda: config.ollama_auth_headers(config.OLLAMA_HOST))]:
        try:
            fn()
            _report(True, f".env {name}", "set")
        except config.ConfigError as exc:
            good = False
            _report(False, f".env {name}", str(exc).splitlines()[0], "edit .env (see .env.example)")
    return good


def check_database() -> bool:
    try:
        from sqlalchemy import text
        from app.database import engine
        with engine.connect() as conn:
            version = conn.execute(text("SHOW server_version")).scalar()
            available = conn.execute(text(
                "SELECT default_version FROM pg_available_extensions WHERE name = 'vector'")).scalar()
        _report(True, "PostgreSQL", f"server {version}")
        _report(available is not None, "pgvector extension",
                f"available ({available})" if available else "not installed",
                "brew install pgvector (works with postgresql@17/@18), then restart Postgres")
        return available is not None
    except Exception as exc:
        _report(False, "PostgreSQL", type(exc).__name__ + ": " + str(exc).splitlines()[0],
                "brew services start postgresql@17 && createdb travel; check DATABASE_URL")
        return False


def check_embeddings() -> None:
    try:
        from app.llm import get_embeddings
        start = time.time()
        dim = len(get_embeddings().embed_query("hello"))
        ok = dim == config.EMBED_DIM
        _report(ok, "Embeddings", f"{config.OLLAMA_EMBED_MODEL}: {dim} dims in {time.time() - start:.1f}s",
                f"set EMBED_DIM={dim} in .env")
    except Exception as exc:
        _report(False, "Embeddings", f"{config.OLLAMA_EMBED_HOST}: {str(exc).splitlines()[0][:120]}",
                f"open the Ollama app (or `ollama serve`), then `ollama pull {config.OLLAMA_EMBED_MODEL}`")


def check_llm() -> None:
    try:
        from app.llm import get_llm
        start = time.time()
        reply = get_llm().invoke("Reply with the single word OK.").content.strip()
        _report(True, "LLM",
                f"{config.OLLAMA_MODEL} answered {reply[:20]!r} in {time.time() - start:.1f}s")
    except Exception as exc:
        msg = str(exc).splitlines()[0][:160]
        hint = ("check OLLAMA_API_KEY at https://ollama.com/settings/keys" if not config.is_local_host(config.OLLAMA_HOST)
                else f"open the Ollama app, then `ollama pull {config.OLLAMA_MODEL}`")
        if "402" in msg or "credits" in msg.lower():
            hint = ("key is valid but the Ollama account has no cloud credits. Either add credits "
                    "at https://ollama.com/pricing, or run a free local model: "
                    "`ollama pull qwen2.5:7b`, then in .env set "
                    "OLLAMA_HOST=http://127.0.0.1:11434 and OLLAMA_MODEL=qwen2.5:7b")
        elif "not found" in msg.lower():
            hint = f"model {config.OLLAMA_MODEL} not available; change OLLAMA_MODEL in .env"
        elif "429" in msg or "limit" in msg.lower():
            hint = "free-tier usage limit reached; wait for the reset"
        _report(False, "LLM", msg, hint)


def check_api() -> None:
    from app.api_client import ApiError, api_get, api_is_up
    if not api_is_up():
        _report(False, "Travel API", f"not running at {config.API_BASE}",
                "start it: uvicorn app.main:app   (or ./scripts/run.sh)", warn_only=True)
        return
    try:
        flights = api_get("/flights")
        _report(True, "Travel API", f"{config.API_BASE} up, {len(flights)} flights, API key accepted")
    except ApiError as exc:
        _report(False, "Travel API", str(exc), "API_KEY in .env must match the running API (restart it)")


def main() -> int:
    skip_llm = "--no-llm" in sys.argv
    print("Travel assistant doctor\n")
    check_python()
    if check_settings():
        check_database()
        check_embeddings()
        if not skip_llm:
            check_llm()
        check_api()
    print("\nAll good - start with ./scripts/run.sh" if all(_results)
          else "\nFix the items marked above, then run this again.")
    return 0 if all(_results) else 1


if __name__ == "__main__":
    sys.exit(main())
