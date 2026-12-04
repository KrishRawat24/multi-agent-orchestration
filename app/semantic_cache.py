"""
app/semantic_cache.py — semantic cache for knowledge (RAG) answers.

Only static knowledge answers are cached (see app/agent.py): flight and
hotel answers depend on live prices and availability, so caching them
would return stale or wrong results.

Guards against the classic semantic-cache failure where two queries are
"similar" but ask about different things ("IndiGo baggage" vs
"Air India baggage"): the cached query and the new one must mention the
same key terms (airlines, cities, topics, numbers), on top of a high
similarity threshold. Entries also expire after a TTL.
"""
import logging
import re
import threading
import time
from typing import Optional, Set

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from app import config
from app.llm import get_embeddings

logger = logging.getLogger(__name__)

# Canonical key term -> spellings that mean it. Two queries must match on
# these to share a cached answer.
_KEY_TERMS = {
    "indigo": ["indigo"],
    "air india": ["air india", "airindia"],
    "spicejet": ["spicejet", "spice jet"],
    "vistara": ["vistara"],
    "delhi": ["delhi"],
    "mumbai": ["mumbai", "bombay"],
    "goa": ["goa"],
    "jaipur": ["jaipur", "pink city"],
    "baggage": ["baggage", "luggage", "bag", "bags", "kg"],
    "cancellation": ["cancel", "cancellation", "cancelled", "canceled"],
    "refund": ["refund", "refunds"],
    "checkin": ["check-in", "check in", "checkin", "web check"],
    "checkout": ["check-out", "check out", "checkout"],
    "id": ["id", "identity", "passport", "aadhaar"],
    "hotel": ["hotel", "hotels"],
    "flight": ["flight", "flights", "domestic", "international"],
}
_KEY_PATTERNS = {
    term: re.compile(r"\b(?:" + "|".join(re.escape(s) for s in spellings) + r")\b", re.I)
    for term, spellings in _KEY_TERMS.items()
}


def key_terms(text: str) -> Set[str]:
    terms = {term for term, pattern in _KEY_PATTERNS.items() if pattern.search(text)}
    terms |= {f"#{n}" for n in re.findall(r"\d+", text)}
    return terms


class SemanticCache:
    def __init__(self, threshold: float = config.CACHE_THRESHOLD,
                 ttl_seconds: int = config.CACHE_TTL_SECONDS,
                 max_entries: int = config.CACHE_MAX_ENTRIES) -> None:
        self._threshold = threshold
        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._store: Optional[InMemoryVectorStore] = None  # built lazily
        self._ids: list[str] = []                           # insertion order
        self._lock = threading.Lock()

    def _get_store(self) -> InMemoryVectorStore:
        if self._store is None:
            self._store = InMemoryVectorStore(get_embeddings())
        return self._store

    def add(self, query: str, response: str) -> None:
        """Store a query and its response. Never raises."""
        try:
            with self._lock:
                store = self._get_store()
                ids = store.add_documents([Document(
                    page_content=query,
                    metadata={"response": response, "created_at": time.time(),
                              "key_terms": sorted(key_terms(query))},
                )])
                self._ids.extend(ids)
                if len(self._ids) > self._max_entries:
                    overflow = self._ids[: len(self._ids) - self._max_entries]
                    store.delete(overflow)
                    del self._ids[: len(overflow)]
            logger.debug("[Semantic Cache] saved %r", query)
        except Exception as exc:
            logger.warning("[Semantic Cache] skipped saving (%s)", exc)

    def get(self, query: str) -> Optional[str]:
        """Return a cached response for an equivalent query, or None."""
        try:
            with self._lock:
                results = self._get_store().similarity_search_with_score(query, k=3)
        except Exception as exc:
            logger.warning("[Semantic Cache] miss (embedding error: %s)", exc)
            return None

        wanted_terms = sorted(key_terms(query))
        now = time.time()
        for document, score in results:
            # InMemoryVectorStore returns cosine similarity in [-1, 1].
            similarity = max(-1.0, min(1.0, float(score)))
            meta = document.metadata
            if similarity < self._threshold:
                continue
            if now - meta.get("created_at", 0) > self._ttl:
                continue
            if meta.get("key_terms") != wanted_terms:
                continue
            logger.info("[Semantic Cache] hit (score=%.3f) for %r", similarity, query)
            return meta["response"]

        logger.debug("[Semantic Cache] miss for %r", query)
        return None
