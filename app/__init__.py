def __init__(self, threshold: float = 0.90) -> None:
    self._threshold = threshold

    self._embeddings = OllamaEmbeddings(
        model=OLLAMA_EMBED_MODEL,
        base_url=OLLAMA_EMBED_HOST,
    )

    self._store = InMemoryVectorStore(self._embeddings)