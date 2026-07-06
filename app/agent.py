import sys
import requests

from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate

from langchain.agents import AgentExecutor, create_tool_calling_agent

from app.llm import get_llm
from app.semantic_cache import SemanticCache

load_dotenv()

API_BASE = "http://localhost:8000"

_answer_cache = SemanticCache(threshold=0.90)

_executor: AgentExecutor | None = None

_BOOKING_KEYWORDS = (
    "book",
    "confirm",
    "reserve",
    "purchase",
    "pay",
    "cancel",
)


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
def propose_booking(
    item_type: str,
    item_id: int,
) -> str:
    """
    Prepare booking.
    Never book automatically.
    """

    endpoint = "flights" if item_type == "flight" else "hotels"

    r = requests.get(
        f"{API_BASE}/{endpoint}",
        timeout=30,
    )

    r.raise_for_status()

    match = next(
        (x for x in r.json() if x["id"] == item_id),
        None,
    )

    if not match:
        return f"{item_type} not found."

    price = (
        match.get("price")
        or match.get("price_per_night")
    )

    return (
        f"Booking ready for "
        f"{item_type} id={item_id} "
        f"(Rs.{price}). "
        f"Ask user to confirm."
    )


TOOLS = [
    search_flights,
    search_hotels,
    propose_booking,
]


PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a travel assistant.

You MUST use the available tools whenever the user asks about flights or hotels.

Do NOT ask follow-up questions if enough information exists.

Rules:

- If the user says "cheap", "cheapest", "budget", or "lowest price",
  call the corresponding search tool with cheapest_only=True.

- If origin and destination are present,
  immediately call search_flights.

- If a city for accommodation is present,
  immediately call search_hotels.

- Never invent prices.

- Never invent IDs.

- Never answer from your own knowledge.

- Always use tools before responding.

- Never book automatically.

If the user chooses a flight or hotel,
call propose_booking and ask for confirmation.
""",
        ),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
)

def build_executor() -> AgentExecutor:
    """Build the agent executor once and reuse it."""
    global _executor

    if _executor is None:
        llm = get_llm(temperature=0)

        agent = create_tool_calling_agent(
            llm=llm,
            tools=TOOLS,
            prompt=PROMPT,
        )

        _executor = AgentExecutor(
            agent=agent,
            tools=TOOLS,
            verbose=True,
            max_iterations=6,
        )

    return _executor


def _is_booking_request(message: str) -> bool:
    """True if the message is a booking/commit action."""
    lowered = message.lower()
    return any(word in lowered for word in _BOOKING_KEYWORDS)


def ask(message: str) -> str:
    # Never cache booking requests
    if _is_booking_request(message):
        print("[Semantic Cache] SKIP (booking request)")
        return build_executor().invoke(
            {"input": message}
        )["output"]

    # Check semantic cache first
    cached = _answer_cache.get(message)

    if cached is not None:
        return cached

    # Cache miss -> call agent
    result = build_executor().invoke(
        {"input": message}
    )

    answer = result["output"]

    # Save response
    _answer_cache.add(
        message,
        answer,
    )

    return answer


if __name__ == "__main__":
    question = (
        " ".join(sys.argv[1:])
        or "Find me a cheap flight from Delhi to Goa and a budget hotel in Goa."
    )

    print("\n=== QUESTION ===")
    print(question)

    print("\n=== ANSWER ===")
    print(ask(question))