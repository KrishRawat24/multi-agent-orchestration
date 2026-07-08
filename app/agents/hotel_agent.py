import requests

from langchain_core.tools import tool
from langchain.agents import AgentExecutor, create_tool_calling_agent

from app.llm import get_llm
from app.prompts.hotel_prompt import HOTEL_PROMPT

API_BASE = "http://localhost:8000"

_executor: AgentExecutor | None = None


# ---------------------- TOOLS ----------------------

@tool
def search_hotels(
    city: str = "",
    max_price: float = 0,
    cheapest_only: bool = False,
) -> str:
    """Search hotels."""

    params = {}

    if city:
        params["city"] = city

    if max_price:
        params["max_price"] = max_price

    if cheapest_only:
        params["cheapest_only"] = True

    r = requests.get(
        f"{API_BASE}/hotels",
        params=params,
        timeout=30,
    )

    r.raise_for_status()

    hotels = r.json()

    if not hotels:
        return "No hotels found."

    return "\n".join(
        f"id={h['id']} | "
        f"{h['name']} | "
        f"Rs.{h['price_per_night']} | "
        f"Rating {h['rating']}"
        for h in hotels
    )


@tool
def propose_hotel_booking(item_id: int) -> str:
    """
    Prepare a hotel booking.
    Never book automatically.
    """

    r = requests.get(
        f"{API_BASE}/hotels",
        timeout=30,
    )

    r.raise_for_status()

    match = next(
        (x for x in r.json() if x["id"] == item_id),
        None,
    )

    if not match:
        return "hotel not found."

    return (
        f"Booking ready for "
        f"hotel id={item_id} "
        f"(Rs.{match['price_per_night']}). "
        f"Ask user to confirm."
    )


TOOLS = [
    search_hotels,
    propose_hotel_booking,
]


def _build_executor() -> AgentExecutor:
    """Build the Hotel Agent executor once and reuse it."""
    global _executor

    if _executor is None:
        llm = get_llm(temperature=0)

        agent = create_tool_calling_agent(
            llm=llm,
            tools=TOOLS,
            prompt=HOTEL_PROMPT,
        )

        _executor = AgentExecutor(
            agent=agent,
            tools=TOOLS,
            verbose=True,
            max_iterations=6,
        )

    return _executor


@tool
def hotel_agent_tool(query: str) -> str:
    """Delegate a hotel-related request (search, compare, or book a
    hotel) to the Hotel Agent."""
    return _build_executor().invoke({"input": query})["output"]
