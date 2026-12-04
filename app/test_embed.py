"""Quick check that the embedding server works:  python -m app.test_embed"""
from app import config
from app.llm import get_embeddings

if __name__ == "__main__":
    print(f"Embedding model {config.OLLAMA_EMBED_MODEL} @ {config.OLLAMA_EMBED_HOST}")
    vector = get_embeddings().embed_query("hello world")
    print(f"SUCCESS: {len(vector)} dimensions (EMBED_DIM in .env is {config.EMBED_DIM})")
    if len(vector) != config.EMBED_DIM:
        print(f"WARNING: set EMBED_DIM={len(vector)} in .env")
