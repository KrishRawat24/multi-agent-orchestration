import requests

from langchain_core.tools import tool
from langchain.agents import AgentExecutor, create_tool_calling_agent

from app.llm import get_llm
from app.prompts.flight_prompt import FLIGHT_PROMPT

API_BASE = "http://localhost:8000"

_executor: AgentExecutor | None = None


# ---------------------- TOOLS ----------------------

@tool
def search_flights(
    city_from: str = "",
    city_to: str = "",
    max_price: float = 0,
    cheapest_only: bool = False,
) -> str:
    """Search available flights."""

    params = {}

    if city_from:
        params["city_from"] = city_from

    if city_to:
        params["city_to"] = city_to

    if max_price:
        params["max_price"] = max_price

    if cheapest_only:
        params["cheapest_only"] = True

    r = requests.get(
        f"{API_BASE}/flights",
        params=params,
        timeout=30,
    )

    r.raise_for_status()

    flights = r.json()

    if not flights:
        return "No flights found."

    return "\n".join(
        f"id={f['id']} | {f['airline']} | "
        f"{f['city_from']} -> {f['city_to']} | "
        f"Rs.{f['price']} | "
        f"{f['departure']}"
        for f in flights
    )


@tool
def propose_flight_booking(item_id: int) -> str:
    """
    Prepare a flight booking.
    Never book automatically.
    """

    r = requests.get(
        f"{API_BASE}/flights",
        timeout=30,
    )

    r.raise_for_status()

    match = next(
        (x for x in r.json() if x["id"] == item_id),
        None,
    )

    if not match:
        return "flight not found."

    return (
        f"Booking ready for "
        f"flight id={item_id} "
        f"(Rs.{match['price']}). "
        f"Ask user to confirm."
    )


TOOLS = [
    search_flights,
    propose_flight_booking,
]


def _build_executor() -> AgentExecutor:
    """Build the Flight Agent executor once and reuse it."""
    global _executor

    if _executor is None:
        llm = get_llm(temperature=0)

        agent = create_tool_calling_agent(
            llm=llm,
            tools=TOOLS,
            prompt=FLIGHT_PROMPT,
        )

        _executor = AgentExecutor(
            agent=agent,
            tools=TOOLS,
            verbose=True,
            max_iterations=6,
        )

    return _executor


@tool
def flight_agent_tool(query: str) -> str:
    """Delegate a flight-related request (search, compare, or book a
    flight) to the Flight Agent."""
    return _build_executor().invoke({"input": query})["output"]
