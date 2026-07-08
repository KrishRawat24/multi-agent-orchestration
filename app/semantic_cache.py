import os
from typing import Optional

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings

load_dotenv()

OLLAMA_EMBED_HOST = os.getenv(
    "OLLAMA_EMBED_HOST",
    "http://127.0.0.1:11434"
)

OLLAMA_EMBED_MODEL = os.getenv(
    "OLLAMA_EMBED_MODEL",
    "embeddinggemma"
)


class SemanticCache:
    """Semantic cache for final LLM responses.

    Stores each user query as an embedding alongside its LLM response. A new
    query that is semantically similar to a stored one returns the cached
    response instead of invoking the LLM again.

    The embedding model and vector store are built once and reused.

    Robustness beyond a naive implementation:
      - Works whether the vector store returns a SIMILARITY (higher = closer)
        or a DISTANCE (lower = closer) score, by normalizing both to a
        0..1 similarity before thresholding.
      - If embedding fails for any reason, get()/add() degrade gracefully
        (treated as a miss / no-op) so the agent still answers.
    """

    def __init__(self, threshold: float = 0.90) -> None:
        self._threshold: float = threshold

        self._embeddings = OllamaEmbeddings(
            model=OLLAMA_EMBED_MODEL,
            base_url=OLLAMA_EMBED_HOST,
)

        self._store = InMemoryVectorStore(self._embeddings)

    @staticmethod
    def _to_similarity(raw_score: float) -> float:
        """Normalize a store score to a 0..1 similarity."""
        if 0.0 <= raw_score <= 1.0:
            return raw_score
        return 1.0 / (1.0 + raw_score)

    def add(self, query: str, response: str) -> None:
        """Store a query and its LLM response in the cache."""
        try:
            print("[Semantic Cache] Saving new response")
            document = Document(
                page_content=query,
                metadata={"response": response},
            )
            self._store.add_documents([document])
        except Exception as exc:
            print(f"[Semantic Cache] Skipped saving (embedding error: {exc})")

    def get(self, query: str) -> Optional[str]:
        """Return a cached response for a similar query, or None on a miss."""
        print("[Semantic Cache] Searching...")
        try:
            results = self._store.similarity_search_with_score(query, k=1)
        except Exception as exc:
            print(f"[Semantic Cache] Cache miss (embedding error: {exc})")
            return None

        if not results:
            print("[Semantic Cache] Cache miss")
            return None

        document, raw_score = results[0]
        similarity = self._to_similarity(raw_score)

        if similarity >= self._threshold:
            print(f"[Semantic Cache] Cache hit (score={similarity:.2f})")
            print("[Semantic Cache] Returning cached response")
            return document.metadata["response"]

        print(f"[Semantic Cache] Cache miss (score={similarity:.2f})")
        return None