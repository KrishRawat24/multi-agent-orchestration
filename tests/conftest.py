"""Test setup. API/DB tests need a Postgres with pgvector:
    TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/travel_test pytest
Everything else runs without a database or an Ollama key."""
import hashlib
import math
import os
import re

import pytest

TEST_DB = os.getenv("TEST_DATABASE_URL")
os.environ["DATABASE_URL"] = TEST_DB or "postgresql://unused:unused@localhost:1/unused"
os.environ["API_KEY"] = "test-api-key-0123456789"
os.environ["OLLAMA_API_KEY"] = "test-ollama-key"
os.environ["API_BASE"] = "http://testserver"

needs_db = pytest.mark.skipif(not TEST_DB, reason="set TEST_DATABASE_URL to run DB tests")


class BagOfWordsEmbeddings:
    """Deterministic stand-in for Ollama embeddings: similar words -> similar vectors."""
    dim = 768

    def _vec(self, text):
        v = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_query(self, text):
        return self._vec(text)

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]


@pytest.fixture
def fake_embeddings(monkeypatch):
    import app.llm
    emb = BagOfWordsEmbeddings()
    monkeypatch.setattr(app.llm, "get_embeddings", lambda: emb)
    import app.semantic_cache, app.database_pgvector  # noqa: E401
    monkeypatch.setattr(app.semantic_cache, "get_embeddings", lambda: emb)
    if TEST_DB:
        monkeypatch.setattr(app.database_pgvector, "get_embeddings", lambda: emb)
    return emb


@pytest.fixture
def api_client(monkeypatch, fake_embeddings):
    """FastAPI TestClient wired in as the agents' HTTP session."""
    from fastapi.testclient import TestClient
    import app.api_client
    from app.main import app as fastapi_app

    with TestClient(fastapi_app) as client:
        monkeypatch.setattr(app.api_client, "_session", client)
        yield client
