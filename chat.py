"""
chat.py — POC2: interactive CLI for the travel assistant.

Reuses app.agent.ask() end to end (booking lane -> router -> tool
registry -> orchestration agent -> semantic cache -> conversation memory).

Run (with the API already running in another terminal):
    python chat.py

Type naturally, e.g. "Find cheapest flight from Delhi to Goa",
"Book the cheapest hotel there for 2 nights", "What's IndiGo's baggage
policy?", then "confirm" to book. Type "exit" or "quit" to leave.
"""
import logging
import sys
import uuid

from app import config

_EXIT_COMMANDS = {"exit", "quit", "/exit", "/quit"}

_HELP = """Commands:
  /pending    show what's waiting for 'confirm'
  /bookings   list your confirmed bookings
  /reset      start a new conversation
  /help       this help
  exit        leave
Try: "cheapest flight Delhi to Goa", "cheapest hotel there for 2 nights",
     "book both", then "confirm". Or: "What's IndiGo's baggage policy?"
"""


def _list_bookings() -> str:
    from app.api_client import ApiError, api_get
    try:
        rows = api_get("/bookings", params={"limit": 10})
    except ApiError as exc:
        return str(exc)
    if not rows:
        return "No bookings yet."
    return "\n".join(f"  #{b['id']}  {b['description']} - Rs.{b['price']:,.0f}" for b in rows)


def _preflight() -> bool:
    """Check settings and the API before the first question."""
    try:
        config.require_database_url()
        config.require_api_key()
        config.ollama_auth_headers(config.OLLAMA_HOST)
    except config.ConfigError as exc:
        print(f"[setup] {exc}")
        return False

    from app.api_client import api_is_up
    if not api_is_up():
        print(f"[setup] The travel API isn't running at {config.API_BASE}.\n"
              "        Start it first in another terminal: uvicorn app.main:app")
        return False
    return True


def main() -> None:
    logging.basicConfig(
        level=logging.INFO if config.AGENT_VERBOSE else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if not _preflight():
        sys.exit(1)

    # imported after preflight so config errors read nicely
    from app.agent import ask, describe_pending, reset_session

    session_id = str(uuid.uuid4())
    print("=== Travel Assistant (POC2) ===")
    print("Type your request, /help for commands, or 'exit' to leave.\n")

    while True:
        try:
            message = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not message:
            continue
        command = message.lower()
        if command in _EXIT_COMMANDS:
            print("Goodbye!")
            break
        if command == "/help":
            print(_HELP)
            continue
        if command == "/pending":
            print(f"\n{describe_pending(session_id)}\n")
            continue
        if command == "/bookings":
            print(f"\n{_list_bookings()}\n")
            continue
        if command == "/reset":
            reset_session(session_id)
            session_id = str(uuid.uuid4())
            print("\nStarted a new conversation.\n")
            continue

        try:
            answer = ask(message, session_id=session_id)
        except Exception as exc:  # last-resort guard; details go to the log
            logging.getLogger(__name__).exception("Unhandled error")
            print(f"[error] {type(exc).__name__}: something went wrong, see the log above.")
            continue

        print(f"\n{answer}\n")


if __name__ == "__main__":
    main()
