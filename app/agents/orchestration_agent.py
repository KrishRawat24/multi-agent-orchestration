"""
app/agents/orchestration_agent.py — Orchestration Agent.

build_executor() takes the list of tools the Router + Tool Registry chose
for this request. Executors are cached per distinct tool set, and the
prompt lists only those tools (using the registry descriptions).
"""
import threading
from typing import Dict, List, Optional, Tuple

from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.tools import BaseTool

from app import config
from app.llm import get_llm
from app.prompts.orchestration_prompt import ORCHESTRATION_PROMPT
from app.tool_registry import all_tools, describe_tools

_executor_cache: Dict[Tuple[str, ...], AgentExecutor] = {}
_lock = threading.Lock()


def build_executor(tools: Optional[List[BaseTool]] = None) -> AgentExecutor:
    """Build (or reuse) an Orchestration Agent executor scoped to `tools`.

    When `tools` is omitted, every registered tool is used (POC1 behaviour).
    """
    selected = tools if tools else all_tools()
    cache_key = tuple(sorted(t.name for t in selected))

    with _lock:
        if cache_key not in _executor_cache:
            prompt = ORCHESTRATION_PROMPT.partial(tool_descriptions=describe_tools(selected))
            agent = create_tool_calling_agent(llm=get_llm(temperature=0),
                                              tools=selected, prompt=prompt)
            _executor_cache[cache_key] = AgentExecutor(
                agent=agent,
                tools=selected,
                verbose=config.AGENT_VERBOSE,
                max_iterations=6,
                handle_parsing_errors=True,
            )
        return _executor_cache[cache_key]
