from langchain.agents import AgentExecutor
from langchain_core.tools import tool

from app.agents.base import build_specialist, run_specialist
from app.api_client import ApiError, api_get
from app.booking import PendingBooking, pending_bookings
from app.prompts.flight_prompt import FLIGHT_PROMPT
from app.session_context import current_session_id

_executor: AgentExecutor | None = None


# ---------------------- TOOLS ----------------------

@tool
def search_flights(
    city_from: str = "",
    city_to: str = "",
    max_price: float = 0,
    cheapest_only: bool = False,
) -> str:
    """Search available flights. Leave a field empty to not filter on it.
    Returns one line per flight starting with its id."""
    params = {}
    if city_from:
        params["city_from"] = city_from
    if city_to:
        params["city_to"] = city_to
    if max_price and max_price > 0:
        params["max_price"] = max_price
    if cheapest_only:
        params["cheapest_only"] = True

    try:
        flights = api_get("/flights", params=params)
    except ApiError as exc:
        return str(exc)

    if not flights:
        return "No flights found."
    return "\n".join(
        f"id={f['id']} | {f['airline']} | {f['city_from']} -> {f['city_to']} | "
        f"Rs.{f['price']} | {f['departure']}"
        for f in flights
    )


@tool
def propose_flight_booking(item_id: int) -> str:
    """Prepare (NOT make) a booking for one flight id taken from
    search_flights results. The user must confirm before anything is booked."""
    try:
        flight = api_get(f"/flights/{int(item_id)}")
    except ApiError as exc:
        return "Flight not found." if exc.status == 404 else str(exc)

    pending_bookings.propose(current_session_id(), PendingBooking(
        item_type="flight",
        item_id=flight["id"],
        description=(f"{flight['airline']} {flight['city_from']}->{flight['city_to']} "
                     f"dep {flight['departure']}"),
        total_price=flight["price"],
    ))
    return (f"Proposed flight id={flight['id']} (Rs.{flight['price']}). "
            "It is NOT booked; the user must reply 'confirm'.")


TOOLS = [search_flights, propose_flight_booking]


def _build_executor() -> AgentExecutor:
    """Build the Flight Agent executor once and reuse it."""
    global _executor
    if _executor is None:
        _executor = build_specialist(FLIGHT_PROMPT, TOOLS)
    return _executor


@tool
def flight_agent_tool(query: str) -> str:
    """Delegate a flight-related request (search, compare, or prepare a
    flight booking) to the Flight Agent. Pass the user's request with any
    details from the conversation (cities, budget, which flight)."""
    return run_specialist(_build_executor(), "flight", query)
