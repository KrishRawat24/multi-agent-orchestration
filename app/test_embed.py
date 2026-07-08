import os
from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings

load_dotenv()

print("HOST:", os.getenv("OLLAMA_HOST"))
print("MODEL:", os.getenv("OLLAMA_EMBED_MODEL"))
print("KEY:", os.getenv("OLLAMA_API_KEY")[:8] + "...")

emb = OllamaEmbeddings(
    model=os.getenv("OLLAMA_EMBED_MODEL"),
    base_url=os.getenv("OLLAMA_HOST"),
    client_kwargs={
        "headers": {
            "Authorization": f"Bearer {os.getenv('OLLAMA_API_KEY')}"
        }
    },
)

print("Creating embedding...")
result = emb.embed_query("hello world")
print("SUCCESS!")
print(result[:10])  # Print first 10 values