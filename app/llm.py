"""LLM + embedding clients, built once and reused."""
from functools import lru_cache

from langchain_ollama import ChatOllama, OllamaEmbeddings

from app import config


@lru_cache(maxsize=4)
def get_llm(temperature: float = 0) -> ChatOllama:
    """Chat model on Ollama (Cloud by default). Cached per temperature."""
    return ChatOllama(
        model=config.OLLAMA_MODEL,
        base_url=config.OLLAMA_HOST,
        temperature=temperature,
        client_kwargs={"headers": config.ollama_auth_headers(config.OLLAMA_HOST)},
    )


@lru_cache(maxsize=1)
def get_embeddings() -> OllamaEmbeddings:
    """Embedding model (local Ollama by default). Shared by RAG + semantic cache."""
    return OllamaEmbeddings(
        model=config.OLLAMA_EMBED_MODEL,
        base_url=config.OLLAMA_EMBED_HOST,
        client_kwargs={"headers": config.ollama_auth_headers(config.OLLAMA_EMBED_HOST)},
    )
