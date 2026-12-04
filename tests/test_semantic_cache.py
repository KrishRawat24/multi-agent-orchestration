import time

from app.semantic_cache import SemanticCache, key_terms


def test_hit_on_rephrasing(fake_embeddings):
    cache = SemanticCache(threshold=0.7)
    cache.add("What is the IndiGo baggage policy?", "15kg")
    assert cache.get("what is IndiGo baggage policy") == "15kg"


def test_different_airline_never_hits(fake_embeddings):
    cache = SemanticCache(threshold=0.0)  # even with no similarity bar
    cache.add("What is the IndiGo baggage policy?", "15kg")
    assert cache.get("What is the Air India baggage policy?") is None


def test_different_topic_never_hits(fake_embeddings):
    cache = SemanticCache(threshold=0.0)
    cache.add("IndiGo baggage policy", "15kg")
    assert cache.get("IndiGo cancellation policy") is None


def test_ttl_expiry(fake_embeddings):
    cache = SemanticCache(threshold=0.5, ttl_seconds=1)
    cache.add("IndiGo baggage policy", "15kg")
    time.sleep(1.1)
    assert cache.get("IndiGo baggage policy") is None


def test_max_entries(fake_embeddings):
    cache = SemanticCache(threshold=0.99, max_entries=2)
    for i in range(5):
        cache.add(f"question {i}", f"answer {i}")
    assert len(cache._ids) == 2
    assert cache.get("question 0") is None
    assert cache.get("question 4") == "answer 4"


def test_key_terms():
    assert key_terms("Air India luggage") == {"air india", "baggage"}
    assert key_terms("15 kg") == {"baggage", "#15"}
