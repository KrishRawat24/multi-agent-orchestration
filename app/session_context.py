"""
app/session_context.py — per-turn context shared with tools.

LangChain tools only receive the arguments the LLM chose. The session id
and the conversation history are set here for the duration of one turn so
specialist agents get the same context as the orchestrator, and so
proposed bookings are attached to the right session.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, List, Optional, Sequence

from langchain_core.messages import BaseMessage

_session_id: ContextVar[str] = ContextVar("session_id", default="default")
_history: ContextVar[Sequence[BaseMessage]] = ContextVar("chat_history", default=())
_turn_error: ContextVar[Optional[List[bool]]] = ContextVar("turn_error", default=None)


@contextmanager
def turn_scope(session_id: str, history: Sequence[BaseMessage]) -> Iterator[None]:
    tokens = (
        _session_id.set(session_id),
        _history.set(tuple(history)),
        _turn_error.set([]),
    )
    try:
        yield
    finally:
        _session_id.reset(tokens[0])
        _history.reset(tokens[1])
        _turn_error.reset(tokens[2])


def current_session_id() -> str:
    return _session_id.get()


def current_history() -> List[BaseMessage]:
    return list(_history.get())


def mark_turn_error() -> None:
    """Tools call this when something failed, so the answer isn't cached."""
    errors = _turn_error.get()
    if errors is not None:
        errors.append(True)


def turn_had_error() -> bool:
    return bool(_turn_error.get())
