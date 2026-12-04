"""
app/database.py — Postgres tables (flights, hotels, bookings) + seed data.

Run once (safe to re-run):  python -m app.database
"""
import logging
from datetime import datetime, timezone

from sqlalchemy import (Boolean, Column, DateTime, Float, Integer, String,
                        create_engine, text)
from sqlalchemy.orm import declarative_base, sessionmaker

from app import config

logger = logging.getLogger(__name__)

engine = create_engine(config.require_database_url(), echo=False, future=True,
                       pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, future=True)
Base = declarative_base()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Flight(Base):
    __tablename__ = "flights"
    id = Column(Integer, primary_key=True, index=True)
    airline = Column(String, nullable=False)
    city_from = Column(String, nullable=False, index=True)
    city_to = Column(String, nullable=False, index=True)
    price = Column(Float, nullable=False)
    departure = Column(String, nullable=False)
    is_cheap = Column(Boolean, default=False)


class Hotel(Base):
    __tablename__ = "hotels"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    city = Column(String, nullable=False, index=True)
    price_per_night = Column(Float, nullable=False)
    rating = Column(Float, nullable=False)
    is_cheap = Column(Boolean, default=False)


class Booking(Base):
    __tablename__ = "bookings"
    id = Column(Integer, primary_key=True, index=True)
    item_type = Column(String, nullable=False)         # "flight" or "hotel"
    item_id = Column(Integer, nullable=False)
    nights = Column(Integer, nullable=False, default=1)  # hotels only; 1 for flights
    description = Column(String, nullable=False)
    price = Column(Float, nullable=False)              # total price, read from DB
    status = Column(String, default="confirmed")
    idempotency_key = Column(String, unique=True, index=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow)


CORE_TABLES = [Flight.__table__, Hotel.__table__, Booking.__table__]

SAMPLE_FLIGHTS = [
    ("IndiGo",    "Delhi",  "Goa",    4200.0, "2026-07-01 06:30", True),
    ("Air India", "Delhi",  "Goa",    6800.0, "2026-07-01 09:15", False),
    ("SpiceJet",  "Delhi",  "Goa",    3900.0, "2026-07-01 21:45", True),
    ("Vistara",   "Delhi",  "Goa",    7300.0, "2026-07-01 14:00", False),
    ("IndiGo",    "Mumbai", "Goa",    2800.0, "2026-07-02 07:00", True),
    ("Air India", "Mumbai", "Goa",    5100.0, "2026-07-02 12:30", False),
    ("IndiGo",    "Delhi",  "Jaipur", 2500.0, "2026-07-03 08:00", True),
    ("Vistara",   "Delhi",  "Jaipur", 4600.0, "2026-07-03 18:20", False),
]

SAMPLE_HOTELS = [
    ("Beachside Inn",     "Goa",    1800.0, 4.1, True),
    ("Sea Breeze Resort", "Goa",    5200.0, 4.6, False),
    ("Backpacker Hostel", "Goa",     900.0, 3.8, True),
    ("Palm Grove Hotel",  "Goa",    3400.0, 4.3, False),
    ("Pink City Stay",    "Jaipur", 1500.0, 4.0, True),
    ("Royal Heritage",    "Jaipur", 6000.0, 4.8, False),
    ("City Center Lodge", "Jaipur", 1200.0, 3.9, True),
]


def _migrate() -> None:
    """Small in-place upgrades for databases created by POC1/POC2."""
    with engine.begin() as conn:
        conn.execute(text(
            "ALTER TABLE bookings ADD COLUMN IF NOT EXISTS nights INTEGER NOT NULL DEFAULT 1"))


def init_db() -> None:
    """Create the core tables and seed sample data if empty. Safe to run repeatedly.

    Only the core tables are created here: rag_documents needs the pgvector
    extension first, which app.database_pgvector.init_pgvector() handles.
    """
    Base.metadata.create_all(engine, tables=CORE_TABLES)
    _migrate()
    with SessionLocal() as db:
        if db.query(Flight).count() == 0:
            for a, f, t, p, dep, cheap in SAMPLE_FLIGHTS:
                db.add(Flight(airline=a, city_from=f, city_to=t,
                              price=p, departure=dep, is_cheap=cheap))
        if db.query(Hotel).count() == 0:
            for n, c, p, r, cheap in SAMPLE_HOTELS:
                db.add(Hotel(name=n, city=c, price_per_night=p,
                             rating=r, is_cheap=cheap))
        db.commit()


if __name__ == "__main__":
    from sqlalchemy.exc import OperationalError
    try:
        init_db()
    except OperationalError as exc:
        raise SystemExit(f"Can't reach PostgreSQL: {str(exc.orig).splitlines()[0]}\n"
                         "Start it (brew services start postgresql@17), create the database "
                         "(createdb travel) and check DATABASE_URL in .env.")
    print("Database initialised with sample flights & hotels.")
