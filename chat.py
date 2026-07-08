"""
chat.py — POC2: interactive CLI for the travel assistant.

Reuses the existing app.agent.ask() pipeline end to end (router ->
tool registry -> orchestration agent -> semantic cache -> conversation
memory). No orchestration logic is duplicated here.

Run:
    python chat.py

Type naturally, e.g. "Find cheapest flight", "Book hotel", "What's
baggage policy?", "Book both". Type "exit" or "quit" to leave.
"""
import logging
import uuid

from dotenv import load_dotenv

from app.agent import ask

load_dotenv()
logging.basicConfig(level=logging.WARNING)

_EXIT_COMMANDS = {"exit", "quit"}


def main() -> None:
    session_id = str(uuid.uuid4())
    print("=== Travel Assistant (POC2) ===")
    print("Type your request, or 'exit' to leave.\n")

    while True:
        try:
            message = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not message:
            continue

        if message.lower() in _EXIT_COMMANDS:
            print("Goodbye!")
            break

        try:
            answer = ask(message, session_id=session_id)
        except Exception as exc:
            print(f"[error] {exc}")
            continue

        print(f"\n{answer}\n")


if __name__ == "__main__":
    main()
