from typing import Dict, List

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage


class ConversationMemory:
    """Per-session dialogue history, independent from the semantic cache.

    The semantic cache stores reusable query->response pairs. This class
    stores the actual back-and-forth turns so the orchestration agent has
    conversational context (e.g. "the one you just mentioned").
    """

    def __init__(self, max_turns: int = 10) -> None:
        self._max_turns = max_turns
        self._sessions: Dict[str, List[BaseMessage]] = {}

    def get_messages(self, session_id: str) -> List[BaseMessage]:
        return list(self._sessions.get(session_id, []))

    def add_user_message(self, session_id: str, content: str) -> None:
        self._append(session_id, HumanMessage(content=content))

    def add_ai_message(self, session_id: str, content: str) -> None:
        self._append(session_id, AIMessage(content=content))

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def _append(self, session_id: str, message: BaseMessage) -> None:
        history = self._sessions.setdefault(session_id, [])
        history.append(message)

        # Cap to the last max_turns turns (1 turn = 1 human + 1 AI message).
        overflow = len(history) - (self._max_turns * 2)
        if overflow > 0:
            del history[:overflow]
