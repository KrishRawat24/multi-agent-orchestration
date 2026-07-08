"""
main.py  —  The API (Step 1) + booking endpoint
-----------------------------------------------
Plain FastAPI. No AI here. Test it in Postman / the browser at /docs.

    GET  /flights?city_from=Delhi&city_to=Goa&max_price=5000
    GET  /hotels?city=Goa&cheapest_only=true
    POST /book        (confirmation gate + idempotency)
    GET  /bookings

Run:  uvicorn app.main:app --reload
"""

from typing import Optional, List
from fastapi import FastAPI, Depends, Query, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database import SessionLocal, Flight, Hotel, Booking, init_db
from app.database_pgvector import init_pgvector

app = FastAPI(title="Travel Data API (POC1)", version="1.0")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@app.on_event("startup")
def _startup():
    init_db()
    init_pgvector()


# ---- Response shapes -----------------------------------------------------
class FlightOut(BaseModel):
    id: int
    airline: str
    city_from: str
    city_to: str
    price: float
    departure: str
    is_cheap: bool

    class Config:
        from_attributes = True


class HotelOut(BaseModel):
    id: int
    name: str
    city: str
    price_per_night: float
    rating: float
    is_cheap: bool

    class Config:
        from_attributes = True


# ---- Search endpoints (pull from DB) -------------------------------------
@app.get("/flights", response_model=List[FlightOut])
def search_flights(
    city_from: Optional[str] = Query(None),
    city_to: Optional[str] = Query(None),
    max_price: Optional[float] = Query(None),
    cheapest_only: bool = Query(False),
    db: Session = Depends(get_db),
):
    print("buid search_flights api methd called.")
    q = db.query(Flight)
    if city_from:
        q = q.filter(Flight.city_from.ilike(city_from))
    if city_to:
        q = q.filter(Flight.city_to.ilike(city_to))
    if max_price is not None:
        q = q.filter(Flight.price <= max_price)
    if cheapest_only:
        q = q.filter(Flight.is_cheap.is_(True))
    return q.order_by(Flight.price.asc()).all()


@app.get("/hotels", response_model=List[HotelOut])
def search_hotels(
    city: Optional[str] = Query(None),
    max_price: Optional[float] = Query(None),
    cheapest_only: bool = Query(False),
    db: Session = Depends(get_db),
):
    print("buid search_hotels api methd called.")
    q = db.query(Hotel)
    if city:
        q = q.filter(Hotel.city.ilike(city))
    if max_price is not None:
        q = q.filter(Hotel.price_per_night <= max_price)
    if cheapest_only:
        q = q.filter(Hotel.is_cheap.is_(True))
    return q.order_by(Hotel.price_per_night.asc()).all()


# ---- Booking (deterministic write path) ----------------------------------
class BookingRequest(BaseModel):
    item_type: str
    item_id: int
    confirmed: bool = False
    idempotency_key: str


class BookingOut(BaseModel):
    id: int
    item_type: str
    item_id: int
    description: str
    price: float
    status: str
    idempotency_key: str

    class Config:
        from_attributes = True


@app.post("/book", response_model=BookingOut)
def create_booking(req: BookingRequest, db: Session = Depends(get_db)):
    """Book a flight/hotel. Confirmation gate + idempotency + price-lock."""
    print("buid create_booking api methd called.")
    if not req.confirmed:
        raise HTTPException(400, "Booking not confirmed. Set confirmed=true.")

    existing = db.query(Booking).filter(
        Booking.idempotency_key == req.idempotency_key).first()
    if existing:
        return existing

    if req.item_type == "flight":
        item = db.query(Flight).filter(Flight.id == req.item_id).first()
        if not item:
            raise HTTPException(404, "Flight not found.")
        description = f"{item.airline} {item.city_from}->{item.city_to} dep {item.departure}"
        price = item.price
    elif req.item_type == "hotel":
        item = db.query(Hotel).filter(Hotel.id == req.item_id).first()
        if not item:
            raise HTTPException(404, "Hotel not found.")
        description = f"{item.name} ({item.city})"
        price = item.price_per_night
    else:
        raise HTTPException(400, "item_type must be 'flight' or 'hotel'.")

    booking = Booking(item_type=req.item_type, item_id=req.item_id,
                      description=description, price=price,
                      status="confirmed", idempotency_key=req.idempotency_key)
    db.add(booking)
    db.commit()
    db.refresh(booking)
    return booking


@app.get("/bookings", response_model=List[BookingOut])
def list_bookings(db: Session = Depends(get_db)):
    print("buid list_bookings api methd called.")
    return db.query(Booking).order_by(Booking.created_at.desc()).all()


@app.get("/")
def root():
    print("buid root api methd called.")
    return {"status": "ok",
            "try": ["/flights?city_to=Goa", "/hotels?city=Goa", "/docs"]}
