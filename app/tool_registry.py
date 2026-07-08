"""
app/tool_registry.py — POC2: Central Tool Registry
----------------------------------------------------
Every specialist tool the Orchestration Agent can delegate to is
registered here once, with metadata (name, domain, description).

Before POC2, app/agents/orchestration_agent.py hard-imported every
specialist tool directly. Now the orchestrator asks this registry for
"tools in domain X" instead of manually importing each one, and the
Router (app/router.py) decides which domains are relevant to a given
request.

Adding a new domain (e.g. "car_rental") going forward only requires
one register_tool() call here - no orchestrator changes.
"""
from dataclasses import dataclass
from typing import Dict, Iterable, List

from langchain_core.tools import BaseTool

from app.agents.flight_agent import flight_agent_tool
from app.agents.hotel_agent import hotel_agent_tool
from app.agents.rag_agent import rag_agent_tool


@dataclass(frozen=True)
class ToolSpec:
    """Metadata for one registered delegate tool."""

    name: str
    domain: str
    description: str
    tool: BaseTool


_REGISTRY: Dict[str, ToolSpec] = {}


def register_tool(name: str, domain: str, description: str, tool: BaseTool) -> None:
    """Register a tool under a domain. Re-registering the same name overwrites it."""
    _REGISTRY[name] = ToolSpec(name=name, domain=domain, description=description, tool=tool)


def all_specs() -> List[ToolSpec]:
    """All registered tool specs, for introspection/debugging."""
    return list(_REGISTRY.values())


def all_domains() -> List[str]:
    """Every domain currently registered, e.g. ['flight', 'hotel', 'rag']."""
    return sorted({spec.domain for spec in _REGISTRY.values()})


def all_tools() -> List[BaseTool]:
    """Every registered tool. Used when the router can't narrow the domain."""
    return [spec.tool for spec in _REGISTRY.values()]


def get_tools_for_domains(domains: Iterable[str]) -> List[BaseTool]:
    """Return only the tools registered under the given domains.

    Falls back to every tool if `domains` is empty or matches nothing,
    so a caller with an unrecognized/empty domain list never ends up
    with zero tools.
    """
    wanted = set(domains)
    if not wanted:
        return all_tools()

    matched = [spec.tool for spec in _REGISTRY.values() if spec.domain in wanted]
    return matched or all_tools()


# ---- POC2: built-in domain registrations --------------------------------
register_tool(
    name="flight_agent_tool",
    domain="flight",
    description="Search, compare, or book flights.",
    tool=flight_agent_tool,
)
register_tool(
    name="hotel_agent_tool",
    domain="hotel",
    description="Search, compare, or book hotels.",
    tool=hotel_agent_tool,
)
register_tool(
    name="rag_agent_tool",
    domain="rag",
    description="Answer knowledge questions (airline policies, "
    "destination info, general travel FAQs).",
    tool=rag_agent_tool,
)
