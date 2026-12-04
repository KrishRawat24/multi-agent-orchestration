"""Shared plumbing for the specialist agents (Flight / Hotel / RAG)."""
import logging
from typing import List

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import BaseTool

from app import config
from app.llm import get_llm
from app.session_context import current_history, mark_turn_error

logger = logging.getLogger(__name__)


def build_specialist(prompt: ChatPromptTemplate, tools: List[BaseTool]) -> AgentExecutor:
    agent = create_tool_calling_agent(llm=get_llm(temperature=0), tools=tools, prompt=prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=config.AGENT_VERBOSE,
        max_iterations=6,
        handle_parsing_errors=True,
    )


def run_specialist(executor: AgentExecutor, name: str, query: str) -> str:
    """Run a specialist with the current conversation history, so follow-ups
    like "book the second one" have context."""
    try:
        result = executor.invoke({"input": query, "chat_history": current_history()})
    except Exception:
        logger.exception("%s agent failed", name)
        mark_turn_error()
        return f"The {name} agent hit an error and couldn't finish this request."
    output = result.get("output", "")
    if "Agent stopped due to" in output:
        mark_turn_error()
    return output
