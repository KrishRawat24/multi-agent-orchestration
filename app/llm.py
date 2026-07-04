"""
llm.py  —  Ollama Cloud client
------------------------------
Uses your FREE Ollama Cloud API key.

Setup:
  1. Sign up at https://ollama.com  (no credit card)
  2. Create a key at https://ollama.com/settings/keys
  3. Put it in your .env as:  OLLAMA_API_KEY=your_key_here

This points LangChain's ChatOllama at the cloud host (https://ollama.com)
and sends your key as a Bearer token. The default model is a free cloud
model; change OLLAMA_MODEL in .env if you like.
"""

import os
from langchain_ollama import ChatOllama

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "https://ollama.com")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gpt-oss:120b")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "")


def get_llm(temperature: float = 0):
    """Return a ChatOllama pointed at Ollama Cloud."""
    if not OLLAMA_API_KEY:
        raise RuntimeError(
            "OLLAMA_API_KEY is not set. Get a free key at "
            "https://ollama.com/settings/keys and put it in your .env file."
        )
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_HOST,
        temperature=temperature,
        client_kwargs={
            "headers": {"Authorization": f"Bearer {OLLAMA_API_KEY}"}
        },
    )
