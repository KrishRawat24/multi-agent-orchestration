from langchain.agents import AgentExecutor
from langchain_core.tools import tool

from app.agents.base import build_specialist, run_specialist
from app.api_client import ApiError, api_get
from app.booking import PendingBooking, pending_bookings
from app.prompts.hotel_prompt import HOTEL_PROMPT
from app.session_context import current_session_id

_executor: AgentExecutor | None = None


# ---------------------- TOOLS ----------------------

@tool
def search_hotels(
    city: str = "",
    max_price: float = 0,
    cheapest_only: bool = False,
) -> str:
    """Search hotels. max_price is per night. Leave a field empty to not
    filter on it. Returns one line per hotel starting with its id."""
    params = {}
    if city:
        params["city"] = city
    if max_price and max_price > 0:
        params["max_price"] = max_price
    if cheapest_only:
        params["cheapest_only"] = True

    try:
        hotels = api_get("/hotels", params=params)
    except ApiError as exc:
        return str(exc)

    if not hotels:
        return "No hotels found."
    return "\n".join(
        f"id={h['id']} | {h['name']} | {h['city']} | Rs.{h['price_per_night']}/night | "
        f"Rating {h['rating']}"
        for h in hotels
    )


@tool
def propose_hotel_booking(item_id: int, nights: int = 1) -> str:
    """Prepare (NOT make) a booking for one hotel id taken from search_hotels
    results, for the given number of nights (1-30). The user must confirm
    before anything is booked."""
    nights = max(1, min(int(nights or 1), 30))
    try:
        hotel = api_get(f"/hotels/{int(item_id)}")
    except ApiError as exc:
        return "Hotel not found." if exc.status == 404 else str(exc)

    total = hotel["price_per_night"] * nights
    pending_bookings.propose(current_session_id(), PendingBooking(
        item_type="hotel",
        item_id=hotel["id"],
        description=f"{hotel['name']} ({hotel['city']}), {nights} night(s)",
        total_price=total,
        nights=nights,
    ))
    return (f"Proposed hotel id={hotel['id']} for {nights} night(s) (Rs.{total}). "
            "It is NOT booked; the user must reply 'confirm'.")


TOOLS = [search_hotels, propose_hotel_booking]


def _build_executor() -> AgentExecutor:
    """Build the Hotel Agent executor once and reuse it."""
    global _executor
    if _executor is None:
        _executor = build_specialist(HOTEL_PROMPT, TOOLS)
    return _executor


@tool
def hotel_agent_tool(query: str) -> str:
    """Delegate a hotel-related request (search, compare, or prepare a
    hotel booking) to the Hotel Agent. Pass the user's request with any
    details from the conversation (city, nights, budget, which hotel)."""
    return run_specialist(_build_executor(), "hotel", query)
