"""End-to-end chat flow with a scripted fake LLM: real router, registry,
LangChain agents, tools, API and Postgres - only the model is fake."""
import uuid
from typing import Any, List

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from tests.conftest import needs_db

pytestmark = needs_db


class ScriptedLLM(BaseChatModel):
    """Returns the next scripted message on every call."""
    script: List[AIMessage]

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if not self.script:
            raise RuntimeError("ScriptedLLM: no more scripted messages")
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self


def call(name, args, i):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"c{i}"}])


@pytest.fixture
def assistant(monkeypatch, api_client):
    import app.agent as agent_mod
    import app.agents.base as base
    import app.agents.flight_agent as fa
    import app.agents.hotel_agent as ha
    import app.agents.orchestration_agent as oa
    from app.booking import pending_bookings
    from app.semantic_cache import SemanticCache

    script: List[AIMessage] = []
    llm = ScriptedLLM(script=script)
    monkeypatch.setattr(base, "get_llm", lambda temperature=0: llm)
    monkeypatch.setattr(oa, "get_llm", lambda temperature=0: llm)
    oa._executor_cache.clear()
    fa._executor = None
    ha._executor = None
    monkeypatch.setattr(agent_mod, "_answer_cache", SemanticCache())
    pending_bookings.clear("s1")
    return llm.script  # pydantic copies the list, so extend this one


def test_propose_then_confirm_books(assistant, api_client):
    from app.agent import ask
    sid = f"s1-{uuid.uuid4().hex[:8]}"  # fresh session: repeat runs mustn't hit an old idempotency key
    assistant.extend([
        call("hotel_agent_tool", {"query": "cheapest hotel in Goa for 2 nights"}, 1),
        call("search_hotels", {"city": "Goa", "cheapest_only": True}, 2),
        call("propose_hotel_booking", {"item_id": 3, "nights": 2}, 3),
        AIMessage(content="Backpacker Hostel is ready. Reply confirm."),
        AIMessage(content="I found Backpacker Hostel, Rs.900/night."),
    ])
    answer = ask("Book the cheapest hotel in Goa for 2 nights", session_id=sid)
    assert "NOT booked yet" in answer and "Backpacker Hostel" in answer and "1,800" in answer

    before = len(api_client.get("/bookings", headers={"X-API-Key": "test-api-key-0123456789"}).json())
    done = ask("confirm", session_id=sid)
    assert "Booked:" in done and "Backpacker Hostel" in done
    after = api_client.get("/bookings", headers={"X-API-Key": "test-api-key-0123456789"}).json()
    assert len(after) == before + 1 and after[0]["price"] == 1800.0


def test_cancel_discards(assistant):
    from app.agent import ask
    assistant.extend([
        call("flight_agent_tool", {"query": "cheapest Delhi to Goa"}, 1),
        call("propose_flight_booking", {"item_id": 3}, 2),
        AIMessage(content="SpiceJet ready."),
        AIMessage(content="SpiceJet is ready."),
    ])
    assert "NOT booked yet" in ask("book cheapest flight Delhi to Goa", session_id="s1")
    assert ask("cancel", session_id="s1") == "OK, nothing was booked."


def test_model_cannot_book_by_itself(assistant, api_client):
    """Even if the model claims it booked, nothing is written without the user's 'confirm'."""
    from app.agent import ask
    assistant.extend([AIMessage(content="Done! I have booked flight 1 for you.")])
    hdr = {"X-API-Key": "test-api-key-0123456789"}
    before = len(api_client.get("/bookings", headers=hdr).json())
    ask("book flight 1", session_id="s1")
    assert len(api_client.get("/bookings", headers=hdr).json()) == before


def test_specialist_sees_history(assistant, monkeypatch):
    from app.agent import ask
    import app.agents.base as base
    seen = {}
    real = base.run_specialist

    def spy(executor, name, query):
        from app.session_context import current_history
        seen["history"] = current_history()
        return real(executor, name, query)

    monkeypatch.setattr("app.agents.hotel_agent.run_specialist", spy)
    assistant.extend([
        AIMessage(content="Flights listed."),
        call("hotel_agent_tool", {"query": "hotel there"}, 1),
        AIMessage(content="Which hotel?"),
        AIMessage(content="Which hotel?"),
    ])
    ask("flights Delhi to Goa", session_id="s2")
    ask("and a hotel there", session_id="s2")
    assert len(seen["history"]) == 2  # previous user + assistant turn


def test_knowledge_answers_are_cached_but_flights_are_not(assistant):
    from app.agent import ask
    assistant.extend([AIMessage(content="IndiGo allows 15kg.")])
    assert ask("What is the IndiGo baggage policy?", session_id="s3") == "IndiGo allows 15kg."
    # No more scripted LLM messages: a second call only works if it's cached.
    assert ask("what is the IndiGo baggage policy", session_id="s3") == "IndiGo allows 15kg."
    assistant.extend([AIMessage(content="Flights A"), AIMessage(content="Flights B")])
    assert ask("cheapest flight Delhi to Goa", session_id="s3") == "Flights A"
    assert ask("cheapest flight Delhi to Goa", session_id="s3") == "Flights B"
