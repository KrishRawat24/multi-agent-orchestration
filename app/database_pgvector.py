import os

from dotenv import load_dotenv
from sqlalchemy import Column, Integer, String, Text, text
from pgvector.sqlalchemy import Vector
from langchain_ollama import OllamaEmbeddings

from app.database import Base, engine, SessionLocal

load_dotenv()

OLLAMA_EMBED_HOST = os.getenv(
    "OLLAMA_EMBED_HOST",
    "http://127.0.0.1:11434",
)

OLLAMA_EMBED_MODEL = os.getenv(
    "OLLAMA_EMBED_MODEL",
    "embeddinggemma",
)

_embeddings = OllamaEmbeddings(
    model=OLLAMA_EMBED_MODEL,
    base_url=OLLAMA_EMBED_HOST,
)


class RagDocument(Base):
    __tablename__ = "rag_documents"
    id = Column(Integer, primary_key=True, index=True)
    category = Column(String, nullable=False, index=True)  # airline_policy | destination_info | faq
    content = Column(Text, nullable=False)
    embedding = Column(Vector())


SAMPLE_DOCUMENTS = [
    ("airline_policy",
     "IndiGo allows 15kg check-in baggage and 7kg cabin baggage on "
     "domestic flights. Cancellations made 4+ hours before departure "
     "incur a fee starting at Rs.3000."),
    ("airline_policy",
     "Air India allows 25kg check-in baggage on domestic economy fares. "
     "Free cancellation is available within 24 hours of booking."),
    ("airline_policy",
     "SpiceJet permits 15kg check-in baggage. Web check-in opens 48 "
     "hours and closes 60 minutes before departure."),
    ("destination_info",
     "Goa is known for its beaches, nightlife, and Portuguese-era "
     "architecture. The best time to visit is between November and "
     "February."),
    ("destination_info",
     "Jaipur, the Pink City, is famous for Amber Fort, City Palace, and "
     "Hawa Mahal. October to March offers the most pleasant weather."),
    ("faq",
     "Refunds for cancelled bookings are processed within 5-7 business "
     "days to the original payment method."),
    ("faq",
     "A valid government-issued photo ID is mandatory for all domestic "
     "flight check-ins."),
    ("faq",
     "Hotel check-in time is typically 12:00 PM and check-out is 11:00 "
     "AM unless early check-in is requested."),
]

def init_pgvector() -> None:
    print("1. Creating extension...")
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

    print("2. Creating tables...")
    Base.metadata.create_all(engine)

    print("3. Opening session...")
    with SessionLocal() as db:

        print("4. Checking if data exists...")
        if db.query(RagDocument).count() == 0:

            print("5. Seeding documents...")

            for i, (category, content) in enumerate(SAMPLE_DOCUMENTS, start=1):
                print(f"Embedding document {i}/8...")
                vector = _embeddings.embed_query(content)

                print(f"Saving document {i}/8...")
                db.add(RagDocument(
                    category=category,
                    content=content,
                    embedding=vector,
                ))

            print("6. Committing...")
            db.commit()

    print("7. PGVector initialization complete.")
'''
def init_pgvector() -> None:
    """Enable the pgvector extension, create the RAG documents table, and
    seed sample knowledge-base content if empty. Safe to run repeatedly."""
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

    Base.metadata.create_all(engine)

    with SessionLocal() as db:
        if db.query(RagDocument).count() == 0:
            for category, content in SAMPLE_DOCUMENTS:
                vector = _embeddings.embed_query(content)
                db.add(RagDocument(
                    category=category,
                    content=content,
                    embedding=vector,
                ))
            db.commit()
'''

def search_documents(query: str, k: int = 3) -> list[str]:
    """Return the top-k most similar document contents for a query."""
    query_vector = _embeddings.embed_query(query)

    with SessionLocal() as db:
        results = (
            db.query(RagDocument)
            .order_by(RagDocument.embedding.cosine_distance(query_vector))
            .limit(k)
            .all()
        )

    return [r.content for r in results]


if __name__ == "__main__":
    init_pgvector()
    print("PGVector initialised with sample travel knowledge base.")
