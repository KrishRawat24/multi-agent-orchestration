"""
app/router.py — POC2: Lightweight Domain Router
--------------------------------------------------
Runs before orchestration. Inspects the raw user query and returns
which domain(s) - "flight", "hotel", "rag" - are relevant, so the
orchestrator only has to load the tools it actually needs (see
app/tool_registry.py).

Rule-based keyword matching handles the vast majority of travel
queries with no extra LLM call. An optional LLM fallback (off by
default; enable with ROUTER_LLM_FALLBACK=true) can be used for
genuinely ambiguous queries that match no keywords. If neither path
finds a domain, the router returns every domain - this is the same
tool exposure POC1 always had, so behaviour never regresses.
"""
import logging
import os
from typing import List, Set

logger = logging.getLogger(__name__)

FLIGHT_KEYWORDS = {
    "flight", "flights", "fly", "flying", "airfare", "airline",
    "airlines", "plane", "airplane",
}

HOTEL_KEYWORDS = {
    "hotel", "hotels", "stay", "accommodation", "resort", "lodge",
    "room", "rooms",
}

RAG_KEYWORDS = {
    "policy", "policies", "baggage", "luggage", "refund", "refunds",
    "cancellation", "faq", "rules", "visa", "weather", "destination",
    "best time to visit",
}

_DOMAIN_KEYWORDS = {
    "flight": FLIGHT_KEYWORDS,
    "hotel": HOTEL_KEYWORDS,
    "rag": RAG_KEYWORDS,
}

_USE_LLM_FALLBACK = os.getenv("ROUTER_LLM_FALLBACK", "false").lower() == "true"


def _rule_based_domains(query: str) -> Set[str]:
    """Cheap keyword match, no LLM call. Case-insensitive substring match."""
    lowered = query.lower()
    return {
        domain
        for domain, keywords in _DOMAIN_KEYWORDS.items()
        if any(keyword in lowered for keyword in keywords)
    }


def _llm_fallback_domains(query: str) -> Set[str]:
    """Ask the LLM to classify domains. Only called when rules find
    nothing and ROUTER_LLM_FALLBACK=true. Degrades to an empty set on
    any failure so the caller falls back to "all domains" safely."""
    try:
        from app.llm import get_llm

        llm = get_llm(temperature=0)
        prompt = (
            "Classify this travel-assistant query into one or more of "
            "these domains: flight, hotel, rag. Reply with only a "
            "comma-separated list of matching domain names, nothing else."
            f"\n\nQuery: {query}"
        )
        response = llm.invoke(prompt).content.lower()
        return {domain for domain in _DOMAIN_KEYWORDS if domain in response}
    except Exception as exc:
        logger.warning("Router LLM fallback failed, defaulting to all domains: %s", exc)
        return set()


def route(query: str) -> List[str]:
    """Return the sorted list of domains relevant to `query`.

    Order: rule-based keywords -> optional LLM fallback (if enabled and
    rules found nothing) -> all domains (safe default).
    """
    domains = _rule_based_domains(query)

    if not domains and _USE_LLM_FALLBACK:
        domains = _llm_fallback_domains(query)

    if not domains:
        from app.tool_registry import all_domains

        logger.info("Router: no domain matched for %r, defaulting to all domains", query)
        return all_domains()

    logger.info("Router: %r -> %s", query, sorted(domains))
    return sorted(domains)
