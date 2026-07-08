import os

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv()

OLLAMA_HOST = os.getenv("OLLAMA_HOST")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY")


def get_llm(temperature: float = 0):
    print(f"Using Ollama model {OLLAMA_MODEL} at {OLLAMA_HOST}")

    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_HOST,
        temperature=temperature,
        client_kwargs={
            "headers": {
                "Authorization": f"Bearer {OLLAMA_API_KEY}"
            }
        },
    )