import sys

from dotenv import load_dotenv

from app.semantic_cache import SemanticCache
from app.memory.conversation_memory import ConversationMemory
from app.agents.orchestration_agent import build_executor

load_dotenv()

_answer_cache = SemanticCache(threshold=0.90)
_conversation_memory = ConversationMemory()

_BOOKING_KEYWORDS = (
    "book",
    "confirm",
    "reserve",
    "purchase",
    "pay",
    "cancel",
)


def _is_booking_request(message: str) -> bool:
    """True if the message is a booking/commit action."""
    lowered = message.lower()
    return any(word in lowered for word in _BOOKING_KEYWORDS)


def ask(message: str, session_id: str = "default") -> str:
    chat_history = _conversation_memory.get_messages(session_id)

    # Never cache booking requests
    if _is_booking_request(message):
        print("[Semantic Cache] SKIP (booking request)")
        answer = build_executor().invoke(
            {"input": message, "chat_history": chat_history}
        )["output"]
        _conversation_memory.add_user_message(session_id, message)
        _conversation_memory.add_ai_message(session_id, answer)
        return answer

    # Check semantic cache first
    cached = _answer_cache.get(message)

    if cached is not None:
        _conversation_memory.add_user_message(session_id, message)
        _conversation_memory.add_ai_message(session_id, cached)
        return cached

    # Cache miss -> call agent
    result = build_executor().invoke(
        {"input": message, "chat_history": chat_history}
    )

    answer = result["output"]

    # Save response
    _answer_cache.add(
        message,
        answer,
    )

    _conversation_memory.add_user_message(session_id, message)
    _conversation_memory.add_ai_message(session_id, answer)

    return answer


if __name__ == "__main__":
    question = (
        " ".join(sys.argv[1:])
        or "Find me a cheap flight from Delhi to Goa and a budget hotel in Goa."
    )

    print("\n=== QUESTION ===")
    print(question)

    print("\n=== ANSWER ===")
    print(ask(question))