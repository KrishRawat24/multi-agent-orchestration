import logging

from langchain.agents import AgentExecutor
from langchain_core.tools import tool

from app.agents.base import build_specialist, run_specialist
from app.prompts.rag_prompt import RAG_PROMPT
from app.session_context import mark_turn_error

logger = logging.getLogger(__name__)

_executor: AgentExecutor | None = None


@tool
def retrieve_documents(query: str) -> str:
    """Retrieve relevant airline policy, destination, or FAQ documents
    for a knowledge question."""
    try:
        from app.database_pgvector import search_documents
        results = search_documents(query, k=3)
    except Exception as exc:
        logger.warning("Knowledge base lookup failed: %s", exc)
        mark_turn_error()
        return ("The knowledge base is unavailable right now (is the local Ollama "
                "embedding server running?).")

    if not results:
        return "No relevant documents found."
    return "\n---\n".join(results)


TOOLS = [retrieve_documents]


def _build_executor() -> AgentExecutor:
    """Build the RAG Agent executor once and reuse it."""
    global _executor
    if _executor is None:
        _executor = build_specialist(RAG_PROMPT, TOOLS)
    return _executor


@tool
def rag_agent_tool(query: str) -> str:
    """Delegate a knowledge question (airline policy, destination info,
    or FAQ) to the RAG Agent."""
    return run_specialist(_build_executor(), "knowledge", query)
