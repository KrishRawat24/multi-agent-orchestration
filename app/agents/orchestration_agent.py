"""
app/agents/orchestration_agent.py — Orchestration Agent.

POC2: build_executor() now accepts an optional list of tools so the
caller (app/agent.py) can hand it only the tools relevant to the
current request's domain(s), as decided by the Router
(app/router.py) + Tool Registry (app/tool_registry.py). Calling
build_executor() with no arguments is unchanged from POC1: it wires
up every registered tool and reuses a single cached executor.
"""
from typing import Dict, List, Optional, Tuple

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.tools import BaseTool

from app.llm import get_llm
from app.prompts.orchestration_prompt import ORCHESTRATION_PROMPT
from app.tool_registry import all_tools

# POC2: executors are cached per distinct tool set (keyed by sorted tool
# names) instead of a single global instance, so different domain
# combinations don't rebuild the agent on every call.
_executor_cache: Dict[Tuple[str, ...], AgentExecutor] = {}


def build_executor(tools: Optional[List[BaseTool]] = None) -> AgentExecutor:
    """Build (or reuse) an Orchestration Agent executor scoped to `tools`.

    The orchestrator only ever sees the specialist *_agent_tool wrappers
    from the tool registry - it never calls the underlying APIs or
    tools directly. When `tools` is omitted, every registered tool is
    used (identical to POC1 behaviour).
    """
    selected = tools if tools is not None else all_tools()
    cache_key = tuple(sorted(t.name for t in selected))

    if cache_key not in _executor_cache:
        llm = get_llm(temperature=0)

        agent = create_tool_calling_agent(
            llm=llm,
            tools=selected,
            prompt=ORCHESTRATION_PROMPT,
        )

        _executor_cache[cache_key] = AgentExecutor(
            agent=agent,
            tools=selected,
            verbose=True,
            max_iterations=6,
        )

    return _executor_cache[cache_key]
