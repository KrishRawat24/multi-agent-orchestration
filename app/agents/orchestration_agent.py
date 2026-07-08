from langchain.agents import AgentExecutor, create_tool_calling_agent

from app.llm import get_llm
from app.prompts.orchestration_prompt import ORCHESTRATION_PROMPT
from app.agents.flight_agent import flight_agent_tool
from app.agents.hotel_agent import hotel_agent_tool
from app.agents.rag_agent import rag_agent_tool

TOOLS = [
    flight_agent_tool,
    hotel_agent_tool,
    rag_agent_tool,
]

_executor: AgentExecutor | None = None


def build_executor() -> AgentExecutor:
    """Build the Orchestration Agent executor once and reuse it.

    The orchestrator only ever sees flight_agent_tool / hotel_agent_tool /
    rag_agent_tool - it never calls the underlying APIs or tools directly.
    """
    global _executor

    if _executor is None:
        llm = get_llm(temperature=0)

        agent = create_tool_calling_agent(
            llm=llm,
            tools=TOOLS,
            prompt=ORCHESTRATION_PROMPT,
        )

        _executor = AgentExecutor(
            agent=agent,
            tools=TOOLS,
            verbose=True,
            max_iterations=6,
        )

    return _executor
