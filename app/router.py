"""
app/router.py — POC2: Lightweight Domain Router
--------------------------------------------------
Runs before orchestration. Inspects the raw user query and returns
which domain(s) - "flight", "hotel", "rag" - are relevant, so the
orchestrator only has to load the tools it actually needs (see
app/tool_registry.py).

Keywords are matched as whole words (so "butterfly" is not "fly" and
"notebook" is not "book"). Trip-planning words ("trip", "vacation", ...)
route to every domain, because those requests usually need more than one.
An optional LLM fallback (ROUTER_LLM_FALLBACK=true) handles queries that
match nothing; otherwise the router returns every domain - the same tool
exposure POC1 always had, so behaviour never regresses.
"""
import logging
import re
from typing import Dict, Iterable, List, Set

from app import config

logger = logging.getLogger(__name__)

FLIGHT_KEYWORDS = {
    "flight", "flights", "fly", "flying", "airfare", "airfares", "airline",
    "airlines", "plane", "planes", "airplane", "airport", "departure",
    "departures", "depart",
}

HOTEL_KEYWORDS = {
    "hotel", "hotels", "stay", "staying", "accommodation", "accommodations",
    "resort", "resorts", "lodge", "hostel", "hostels", "inn", "room", "rooms",
    "night", "nights", "sleep",
}

RAG_KEYWORDS = {
    "policy", "policies", "baggage", "luggage", "cabin bag", "refund",
    "refunds", "cancellation", "cancellations", "faq", "faqs", "rules",
    "visa", "weather", "destination", "best time", "best time to visit",
    "check-in", "check in", "checkin", "check-out", "check out", "id proof",
    "photo id", "documents", "famous", "known for", "things to do",
}

# Requests like "plan a trip to Goa" usually span several domains.
ALL_DOMAIN_KEYWORDS = {
    "trip", "trips", "travel", "vacation", "holiday", "holidays", "itinerary",
    "getaway", "plan",
}

_DOMAIN_KEYWORDS: Dict[str, Set[str]] = {
    "flight": FLIGHT_KEYWORDS,
    "hotel": HOTEL_KEYWORDS,
    "rag": RAG_KEYWORDS,
}


def _compile(words: Iterable[str]) -> re.Pattern:
    # Longest first so multi-word phrases win; \b = whole words only.
    parts = sorted((re.escape(w) for w in words), key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b", re.IGNORECASE)


_PATTERNS = {domain: _compile(words) for domain, words in _DOMAIN_KEYWORDS.items()}
_ALL_PATTERN = _compile(ALL_DOMAIN_KEYWORDS)


def _rule_based_domains(query: str) -> Set[str]:
    """Cheap whole-word keyword match, no LLM call."""
    if _ALL_PATTERN.search(query):
        return set(_DOMAIN_KEYWORDS)
    return {domain for domain, pattern in _PATTERNS.items() if pattern.search(query)}


def _llm_fallback_domains(query: str) -> Set[str]:
    """Ask the LLM to classify domains. Only called when rules find
    nothing and ROUTER_LLM_FALLBACK=true. Degrades to an empty set on
    any failure so the caller falls back to "all domains" safely."""
    try:
        from app.llm import get_llm

        prompt = (
            "Classify this travel-assistant query into one or more of "
            "these domains: flight, hotel, rag. Reply with only a "
            "comma-separated list of matching domain names, nothing else."
            f"\n\nQuery: {query[:500]}"
        )
        response = get_llm(temperature=0).invoke(prompt).content.lower()
        return {domain for domain in _DOMAIN_KEYWORDS if re.search(rf"\b{domain}\b", response)}
    except Exception as exc:
        logger.warning("Router LLM fallback failed, defaulting to all domains: %s", exc)
        return set()


def route(query: str) -> List[str]:
    """Return the sorted list of domains relevant to `query`.

    Order: rule-based keywords -> optional LLM fallback (if enabled and
    rules found nothing) -> all domains (safe default).
    """
    domains = _rule_based_domains(query)

    if not domains and config.ROUTER_LLM_FALLBACK:
        domains = _llm_fallback_domains(query)

    if not domains:
        from app.tool_registry import all_domains

        logger.info("Router: no domain matched for %r, defaulting to all domains", query)
        return all_domains()

    logger.info("Router: %r -> %s", query, sorted(domains))
    return sorted(domains)
