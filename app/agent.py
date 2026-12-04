"""
app/agent.py — one entry point for a chat turn: ask(message, session_id).

Turn pipeline:
  1. Booking lane (deterministic, no LLM): if the user explicitly confirms
     or cancels and something is pending, book / discard it via POST /book.
  2. Router -> Tool Registry -> Orchestration Agent (agent lane).
  3. Semantic cache, used only for knowledge (RAG-only) questions.
  4. If the agents prepared a booking this turn, append a deterministic
     "ready to book - reply 'confirm'" summary.
"""
import logging
import re
import sys
from typing import List

from langchain_core.messages import BaseMessage

from app import config
from app.agents.orchestration_agent import build_executor
from app.booking import (execute_pending, is_cancellation, is_confirmation,
                         pending_bookings, pending_summary)
from app.memory.conversation_memory import ConversationMemory
from app.router import route
from app.semantic_cache import SemanticCache
from app.session_context import turn_had_error, turn_scope
from app.tool_registry import get_tools_for_domains

logger = logging.getLogger(__name__)

_answer_cache = SemanticCache()
_conversation_memory = ConversationMemory()

# Messages that refer back to earlier turns can't be answered from a cache.
_REFERENTIAL = re.compile(
    r"\b(it|its|that|this|those|these|them|they|there|same|above|previous|"
    r"earlier|one|ones|what about|how about)\b", re.I)
_BOOKING_WORDS = re.compile(r"\b(book|booking|reserve|purchase|pay|confirm)\b", re.I)


def _cacheable(message: str, domains: List[str]) -> bool:
    return (domains == ["rag"]
            and not _REFERENTIAL.search(message)
            and not _BOOKING_WORDS.search(message))


def _invoke_orchestrator(message: str, domains: List[str],
                         chat_history: List[BaseMessage]) -> str:
    tools = get_tools_for_domains(domains)
    logger.info("Routed message to domains=%s tools=%s", domains, [t.name for t in tools])
    result = build_executor(tools=tools).invoke({"input": message, "chat_history": chat_history})
    return result["output"]


def _friendly_model_error(exc: Exception) -> str:
    text = f"{type(exc).__name__} {exc}".lower()
    if "401" in text or "unauthorized" in text:
        return "The model rejected OLLAMA_API_KEY. Check it in .env (python -m app.doctor)."
    if "402" in text or "credits" in text:
        return ("Your Ollama account has no cloud credits. Add credits at https://ollama.com/pricing "
                "or switch to a local model (see python -m app.doctor).")
    if "429" in text or "rate limit" in text or "usage limit" in text:
        return "Ollama Cloud usage limit reached. Wait for the reset and try again."
    if "not found" in text and "model" in text:
        return f"Model {config.OLLAMA_MODEL} isn't available. Change OLLAMA_MODEL in .env."
    if any(w in text for w in ("connect", "timeout", "timed out", "proxy")):
        return "Couldn't reach Ollama Cloud (internet connection?). Please try again."
    return "Sorry, something went wrong while talking to the model. Please try again."


def _remember(session_id: str, message: str, answer: str) -> str:
    _conversation_memory.add_user_message(session_id, message)
    _conversation_memory.add_ai_message(session_id, answer)
    return answer


def reset_session(session_id: str) -> None:
    """Forget the conversation and any pending bookings for this session."""
    _conversation_memory.clear(session_id)
    pending_bookings.clear(session_id)


def describe_pending(session_id: str) -> str:
    pending = pending_bookings.list(session_id)
    return pending_summary(pending) if pending else "Nothing is waiting to be booked."


def ask(message: str, session_id: str = "default") -> str:
    message = (message or "").strip()
    if not message:
        return "Please type a request."
    if len(message) > config.MAX_MESSAGE_CHARS:
        return f"That message is too long (max {config.MAX_MESSAGE_CHARS} characters)."

    # 1. Deterministic booking lane - only the user's own words can book.
    if pending_bookings.list(session_id):
        if is_confirmation(message):
            return _remember(session_id, message, execute_pending(session_id))
        if is_cancellation(message):
            pending_bookings.clear(session_id)
            return _remember(session_id, message, "OK, nothing was booked.")

    chat_history = _conversation_memory.get_messages(session_id)
    domains = route(message)
    use_cache = _cacheable(message, domains)

    # 2. Knowledge answers can come from the cache.
    if use_cache:
        cached = _answer_cache.get(message)
        if cached is not None:
            return _remember(session_id, message, cached)

    # 3. Agent lane.
    version_before = pending_bookings.version(session_id)
    with turn_scope(session_id, chat_history):
        try:
            answer = _invoke_orchestrator(message, domains, chat_history)
        except Exception as exc:
            # Full traceback only in verbose mode; one line otherwise.
            logger.error("Orchestrator failed: %s: %s", type(exc).__name__, exc,
                         exc_info=config.AGENT_VERBOSE)
            return _friendly_model_error(exc)
        had_error = turn_had_error()

    if use_cache and not had_error and "Agent stopped due to" not in answer:
        _answer_cache.add(message, answer)

    # 4. Show exactly what is waiting for confirmation (not the LLM's wording).
    if pending_bookings.version(session_id) != version_before:
        pending = pending_bookings.list(session_id)
        if pending:
            answer = f"{answer}\n\n{pending_summary(pending)}"

    return _remember(session_id, message, answer)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    question = (
        " ".join(sys.argv[1:])
        or "Find me a cheap flight from Delhi to Goa and a budget hotel in Goa."
    )
    print("\n=== QUESTION ===")
    print(question)
    print("\n=== ANSWER ===")
    print(ask(question))
