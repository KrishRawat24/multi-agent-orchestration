"""
agent.py  —  Single-agent orchestration (Step 2)
------------------------------------------------
The API (main.py) is wrapped as TOOLS and given to one agent running on
Ollama Cloud. The agent decides which tool to call from a plain-language
request.

    user text -> agent (Ollama Cloud) -> tool -> your API -> DB -> back

The agent can search and PROPOSE a booking, but never books by itself.
Booking is a separate, explicit step (POST /book with confirmed=true).

Prereqs:
  - Step-1 API running:  uvicorn app.main:app --reload
  - OLLAMA_API_KEY set in .env
Run:
  python -m app.agent            # runs the demo question
  python -m app.agent "your question here"
"""

import sys
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate

from app.llm import get_llm

load_dotenv()

API_BASE = "http://localhost:8000"


# ---- TOOLS: each wraps a call to the Step-1 API --------------------------
@tool
def search_flights(city_from: str = "", city_to: str = "",
                   max_price: float = 0, cheapest_only: bool = False) -> str:
    """Search available flights. Provide origin (city_from), destination
    (city_to), an optional max_price, and cheapest_only=True to restrict to
    budget flights. Use this for anything about flying between cities."""
    params = {}
    if city_from:
        params["city_from"] = city_from
    if city_to:
        params["city_to"] = city_to
    if max_price:
        params["max_price"] = max_price
    if cheapest_only:
        params["cheapest_only"] = True
    r = requests.get(f"{API_BASE}/flights", params=params, timeout=30)
    r.raise_for_status()
    flights = r.json()
    if not flights:
        return "No flights found for those criteria."
    return "Flights found:\n" + "\n".join(
        f"id={f['id']} {f['airline']} {f['city_from']}->{f['city_to']} "
        f"Rs.{f['price']:.0f} dep {f['departure']}" for f in flights)


@tool
def search_hotels(city: str = "", max_price: float = 0,
                  cheapest_only: bool = False) -> str:
    """Search available hotels to STAY in a city. Provide the city, an
    optional max_price per night, and cheapest_only=True for budget hotels.
    Do NOT use this for flights."""
    params = {}
    if city:
        params["city"] = city
    if max_price:
        params["max_price"] = max_price
    if cheapest_only:
        params["cheapest_only"] = True
    r = requests.get(f"{API_BASE}/hotels", params=params, timeout=30)
    r.raise_for_status()
    hotels = r.json()
    if not hotels:
        return "No hotels found for those criteria."
    return "Hotels found:\n" + "\n".join(
        f"id={h['id']} {h['name']} ({h['city']}) Rs.{h['price_per_night']:.0f}"
        f"/night rating {h['rating']}" for h in hotels)


@tool
def propose_booking(item_type: str, item_id: int) -> str:
    """Prepare a booking for the user to confirm once they pick a specific
    flight or hotel. item_type is 'flight' or 'hotel', item_id from the
    search results. This does NOT book — it only asks the user to confirm.
    Never book automatically."""
    endpoint = "flights" if item_type == "flight" else "hotels"
    r = requests.get(f"{API_BASE}/{endpoint}", timeout=30)
    r.raise_for_status()
    match = next((x for x in r.json() if x["id"] == item_id), None)
    if not match:
        return f"No {item_type} found with id {item_id}."
    price = match.get("price") or match.get("price_per_night")
    return (f"Ready to book {item_type} id={item_id} (Rs.{price:.0f}). "
            f"Ask the user to confirm before booking. Do NOT book automatically.")


TOOLS = [search_flights, search_hotels, propose_booking]

PROMPT = PromptTemplate.from_template(
    """You are a travel assistant. Help the user find flights and hotels.
Use the tools to fetch real data — never invent flights or prices.

RULES:
- You may search and propose options.
- You must NEVER book anything yourself. When the user picks something,
  use propose_booking and ask them to confirm. The actual booking is done
  by the system only after explicit user confirmation.

You have access to these tools:
{tools}

Use this format:
Question: the user's request
Thought: think about what to do
Action: the tool to use, one of [{tool_names}]
Action Input: the input to the tool
Observation: the tool result
... (repeat Thought/Action/Observation as needed)
Thought: I now know the final answer
Final Answer: the answer to the user

Question: {input}
{agent_scratchpad}"""
)


def build_executor():
    llm = get_llm(temperature=0)
    agent = create_react_agent(llm, TOOLS, PROMPT)
    return AgentExecutor(agent=agent, tools=TOOLS, verbose=True,
                         handle_parsing_errors=True, max_iterations=6)


def ask(message: str) -> str:
    executor = build_executor()
    result = executor.invoke({"input": message})
    return result["output"]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or (
        "Find me a cheap flight from Delhi to Goa under 5000, "
        "and a budget hotel in Goa.")
    print("\n=== QUESTION ===\n", question, "\n")
    print("\n=== ANSWER ===\n", ask(question))
