"""
main.py — Travel Data API (plain FastAPI, no AI here).

    GET  /                  health (no auth)
    GET  /health            health + DB check (no auth)
    GET  /flights           search            (X-API-Key)
    GET  /flights/{id}      one flight        (X-API-Key)
    GET  /hotels            search            (X-API-Key)
    GET  /hotels/{id}       one hotel         (X-API-Key)
    POST /book              confirmed booking (X-API-Key)
    GET  /bookings          list bookings     (X-API-Key)

Run:  uvicorn app.main:app --reload       (binds to 127.0.0.1 by default)
"""
import logging
import secrets
from contextlib import asynccontextmanager
from typing import List, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import config
from app.database import Booking, Flight, Hotel, SessionLocal, init_db

logger = logging.getLogger("travel_api")

_API_KEY = config.require_api_key()  # fail fast at startup if missing


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    # The knowledge base needs the embedding server. Don't block the API if
    # it's down - RAG initialises itself lazily on first use instead.
    try:
        from app.database_pgvector import init_pgvector
        init_pgvector()
    except Exception as exc:
        logger.warning("RAG knowledge base not initialised yet (%s). "
                       "Start Ollama and run `python -m app.database_pgvector`.", exc)
    yield


app = FastAPI(title="Travel Data API (POC2)", version="2.0", lifespan=lifespan)

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: Optional[str] = Security(_api_key_header)) -> None:
    if not key or not secrets.compare_digest(key, _API_KEY):
        raise HTTPException(401, "Missing or invalid API key.")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ---- Response shapes -----------------------------------------------------
class FlightOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    airline: str
    city_from: str
    city_to: str
    price: float
    departure: str
    is_cheap: bool


class HotelOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    city: str
    price_per_night: float
    rating: float
    is_cheap: bool


def CityParam():
    # A fresh Query per parameter: FastAPI must not share one FieldInfo.
    return Query(None, min_length=1, max_length=64)


def _same_city(column, value: str):
    # Exact, case-insensitive match. (ILIKE would treat user-supplied % and _
    # as wildcards, e.g. city_from=% would match every row.)
    return func.lower(column) == value.strip().lower()


# ---- Health ----------------------------------------------------------------
@app.get("/")
def root():
    return {"status": "ok", "docs": "/docs"}


@app.get("/health")
def health(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        raise HTTPException(503, "database unavailable")
    return {"status": "ok"}


# ---- Search endpoints (pull from DB) -------------------------------------
@app.get("/flights", response_model=List[FlightOut], dependencies=[Depends(require_api_key)])
def search_flights(
    city_from: Optional[str] = CityParam(),
    city_to: Optional[str] = CityParam(),
    max_price: Optional[float] = Query(None, gt=0),
    cheapest_only: bool = Query(False),
    db: Session = Depends(get_db),
):
    q = db.query(Flight)
    if city_from:
        q = q.filter(_same_city(Flight.city_from, city_from))
    if city_to:
        q = q.filter(_same_city(Flight.city_to, city_to))
    if max_price is not None:
        q = q.filter(Flight.price <= max_price)
    if cheapest_only:
        q = q.filter(Flight.is_cheap.is_(True))
    return q.order_by(Flight.price.asc()).limit(100).all()


@app.get("/flights/{flight_id}", response_model=FlightOut, dependencies=[Depends(require_api_key)])
def get_flight(flight_id: int, db: Session = Depends(get_db)):
    flight = db.get(Flight, flight_id)
    if not flight:
        raise HTTPException(404, "Flight not found.")
    return flight


@app.get("/hotels", response_model=List[HotelOut], dependencies=[Depends(require_api_key)])
def search_hotels(
    city: Optional[str] = CityParam(),
    max_price: Optional[float] = Query(None, gt=0),
    cheapest_only: bool = Query(False),
    db: Session = Depends(get_db),
):
    q = db.query(Hotel)
    if city:
        q = q.filter(_same_city(Hotel.city, city))
    if max_price is not None:
        q = q.filter(Hotel.price_per_night <= max_price)
    if cheapest_only:
        q = q.filter(Hotel.is_cheap.is_(True))
    return q.order_by(Hotel.price_per_night.asc()).limit(100).all()


@app.get("/hotels/{hotel_id}", response_model=HotelOut, dependencies=[Depends(require_api_key)])
def get_hotel(hotel_id: int, db: Session = Depends(get_db)):
    hotel = db.get(Hotel, hotel_id)
    if not hotel:
        raise HTTPException(404, "Hotel not found.")
    return hotel


# ---- Booking (deterministic write path) ----------------------------------
class BookingRequest(BaseModel):
    item_type: Literal["flight", "hotel"]
    item_id: int = Field(gt=0)
    nights: int = Field(1, ge=1, le=30)
    confirmed: bool = False
    idempotency_key: str = Field(min_length=8, max_length=128,
                                 pattern=r"^[A-Za-z0-9:_.\-]+$")


class BookingOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    item_type: str
    item_id: int
    nights: int
    description: str
    price: float
    status: str
    idempotency_key: str


def _same_request(existing: Booking, req: BookingRequest, nights: int) -> bool:
    return (existing.item_type, existing.item_id, existing.nights) == (req.item_type, req.item_id, nights)


@app.post("/book", response_model=BookingOut, dependencies=[Depends(require_api_key)])
def create_booking(req: BookingRequest, db: Session = Depends(get_db)):
    """Book a flight/hotel. Confirmation gate + idempotency + price-lock."""
    if not req.confirmed:
        raise HTTPException(400, "Booking not confirmed. Set confirmed=true.")

    nights = req.nights if req.item_type == "hotel" else 1

    existing = db.query(Booking).filter(Booking.idempotency_key == req.idempotency_key).first()
    if existing:
        if not _same_request(existing, req, nights):
            raise HTTPException(409, "idempotency_key was already used for a different booking.")
        return existing

    if req.item_type == "flight":
        item = db.get(Flight, req.item_id)
        if not item:
            raise HTTPException(404, "Flight not found.")
        description = f"{item.airline} {item.city_from}->{item.city_to} dep {item.departure}"
        price = item.price
    else:
        item = db.get(Hotel, req.item_id)
        if not item:
            raise HTTPException(404, "Hotel not found.")
        description = f"{item.name} ({item.city}), {nights} night(s)"
        price = item.price_per_night * nights

    booking = Booking(item_type=req.item_type, item_id=req.item_id, nights=nights,
                      description=description, price=price, status="confirmed",
                      idempotency_key=req.idempotency_key)
    db.add(booking)
    try:
        db.commit()
    except IntegrityError:
        # Two identical requests raced; the other one won. Return its booking.
        db.rollback()
        existing = db.query(Booking).filter(Booking.idempotency_key == req.idempotency_key).first()
        if existing and _same_request(existing, req, nights):
            return existing
        raise HTTPException(409, "idempotency_key was already used for a different booking.")
    db.refresh(booking)
    logger.info("Booking %s created (%s #%s)", booking.id, booking.item_type, booking.item_id)
    return booking


@app.get("/bookings", response_model=List[BookingOut], dependencies=[Depends(require_api_key)])
def list_bookings(limit: int = Query(50, ge=1, le=500), db: Session = Depends(get_db)):
    return db.query(Booking).order_by(Booking.created_at.desc()).limit(limit).all()
