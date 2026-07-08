from langchain_core.tools import tool
from langchain.agents import AgentExecutor, create_tool_calling_agent

from app.llm import get_llm
from app.prompts.rag_prompt import RAG_PROMPT
from app.database_pgvector import search_documents

_executor: AgentExecutor | None = None


@tool
def retrieve_documents(query: str) -> str:
    """Retrieve relevant airline policy, destination, or FAQ documents
    for a knowledge question."""
    results = search_documents(query, k=3)

    if not results:
        return "No relevant documents found."

    return "\n---\n".join(results)


TOOLS = [
    retrieve_documents,
]


def _build_executor() -> AgentExecutor:
    """Build the RAG Agent executor once and reuse it."""
    global _executor

    if _executor is None:
        llm = get_llm(temperature=0)

        agent = create_tool_calling_agent(
            llm=llm,
            tools=TOOLS,
            prompt=RAG_PROMPT,
        )

        _executor = AgentExecutor(
            agent=agent,
            tools=TOOLS,
            verbose=True,
            max_iterations=6,
        )

    return _executor


@tool
def rag_agent_tool(query: str) -> str:
    """Delegate a knowledge question (airline policy, destination info,
    or FAQ) to the RAG Agent."""
    return _build_executor().invoke({"input": query})["output"]
