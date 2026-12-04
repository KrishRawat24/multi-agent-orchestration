"""
app/database_pgvector.py — RAG knowledge base on pgvector.

Run once (safe to re-run):  python -m app.database_pgvector
Needs the embedding server (local Ollama: `ollama pull embeddinggemma`).
"""
import logging
import threading

from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, Integer, String, Text, text

from app import config
from app.database import Base, SessionLocal, engine
from app.llm import get_embeddings

logger = logging.getLogger(__name__)

_init_lock = threading.Lock()
_ready = False


class RagDocument(Base):
    __tablename__ = "rag_documents"
    id = Column(Integer, primary_key=True, index=True)
    category = Column(String, nullable=False, index=True)  # airline_policy | destination_info | faq
    content = Column(Text, nullable=False)
    embedding = Column(Vector(config.EMBED_DIM), nullable=False)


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


def _ensure_schema() -> None:
    """Create the extension, table and index. Rebuilds the table if it was
    created by an older version without a fixed vector dimension (it only
    holds seed data, which is re-embedded below)."""
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        current_dim = conn.execute(text(
            "SELECT atttypmod FROM pg_attribute "
            "WHERE attrelid = to_regclass('rag_documents') AND attname = 'embedding'"
        )).scalar()
        if current_dim is not None and current_dim != config.EMBED_DIM:
            logger.warning("Rebuilding rag_documents (embedding dim %s -> %s)",
                           current_dim, config.EMBED_DIM)
            conn.execute(text("DROP TABLE rag_documents"))
        RagDocument.__table__.create(conn, checkfirst=True)

    # HNSW needs pgvector >= 0.5; the table works without it, just slower.
    try:
        with engine.begin() as conn:
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS rag_documents_embedding_hnsw "
                "ON rag_documents USING hnsw (embedding vector_cosine_ops)"))
    except Exception as exc:  # pragma: no cover - depends on pgvector version
        logger.warning("Could not create HNSW index (older pgvector?): %s", exc)


def init_pgvector() -> None:
    """Create schema and seed + embed the sample documents if the table is empty."""
    global _ready
    with _init_lock:
        if _ready:
            return
        _ensure_schema()
        with SessionLocal() as db:
            if db.query(RagDocument).count() == 0:
                logger.info("Embedding %d knowledge-base documents...", len(SAMPLE_DOCUMENTS))
                vectors = get_embeddings().embed_documents([c for _, c in SAMPLE_DOCUMENTS])
                if vectors and len(vectors[0]) != config.EMBED_DIM:
                    raise RuntimeError(
                        f"Embedding model returned {len(vectors[0])} dims but EMBED_DIM="
                        f"{config.EMBED_DIM}. Set EMBED_DIM={len(vectors[0])} in .env.")
                for (category, content), vector in zip(SAMPLE_DOCUMENTS, vectors):
                    db.add(RagDocument(category=category, content=content, embedding=vector))
                db.commit()
        _ready = True


def search_documents(query: str, k: int = 3) -> list[str]:
    """Return the top-k most similar document contents for a query."""
    init_pgvector()  # no-op after the first successful call
    query_vector = get_embeddings().embed_query(query)
    with SessionLocal() as db:
        results = (
            db.query(RagDocument)
            .order_by(RagDocument.embedding.cosine_distance(query_vector))
            .limit(k)
            .all()
        )
    return [r.content for r in results]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        init_pgvector()
    except Exception as exc:
        first_line = str(getattr(exc, "orig", exc)).splitlines()[0]
        raise SystemExit(f"Knowledge base setup failed: {type(exc).__name__}: {first_line}\n"
                         "Check: Postgres running + pgvector installed (brew install pgvector), "
                         "Ollama running + `ollama pull embeddinggemma`. "
                         "`python -m app.doctor` shows which one.")
    print("PGVector initialised with sample travel knowledge base.")
