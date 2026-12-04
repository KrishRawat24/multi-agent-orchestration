"""
app/booking.py — the deterministic booking lane.

The LLM never books. Specialist agents can only *propose* a booking, which
lands in a per-session pending list. A booking is created only when the
user's own message is an explicit confirmation ("confirm", "yes",
"book both", ...). That check is plain Python, so text inside a tool
result or a prompt-injection attempt can't trigger a booking.
"""
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List

from app import config
from app.api_client import ApiError, api_post


@dataclass
class PendingBooking:
    item_type: str          # "flight" | "hotel"
    item_id: int
    description: str
    total_price: float
    nights: int = 1
    created_at: float = field(default_factory=time.monotonic)

    def label(self) -> str:
        return f"{self.item_type.title()}: {self.description} - Rs.{self.total_price:,.0f}"


class PendingBookings:
    """At most one pending flight and one pending hotel per session."""

    def __init__(self, ttl_seconds: int) -> None:
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._by_session: Dict[str, Dict[str, PendingBooking]] = {}
        self._version: Dict[str, int] = {}

    def propose(self, session_id: str, booking: PendingBooking) -> None:
        with self._lock:
            self._by_session.setdefault(session_id, {})[booking.item_type] = booking
            self._version[session_id] = self._version.get(session_id, 0) + 1

    def list(self, session_id: str) -> List[PendingBooking]:
        with self._lock:
            items = self._by_session.get(session_id, {})
            now = time.monotonic()
            for key in [k for k, b in items.items() if now - b.created_at > self._ttl]:
                del items[key]
            return sorted(items.values(), key=lambda b: b.item_type)

    def version(self, session_id: str) -> int:
        with self._lock:
            return self._version.get(session_id, 0)

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._by_session.pop(session_id, None)


pending_bookings = PendingBookings(config.PENDING_BOOKING_TTL_SECONDS)


# ---- Recognising an explicit yes / no ------------------------------------
_CONFIRM_PHRASES = {
    "yes", "y", "yep", "yeah", "ok", "okay", "sure", "confirm", "confirmed",
    "go ahead", "proceed", "do it", "book", "book it", "book them",
    "book both", "book all", "book both of them", "book all of them",
    "confirm booking", "confirm the booking", "confirm both", "confirm all",
    "yes confirm", "yes book it", "yes book both", "yes go ahead", "yes please",
}
_CANCEL_PHRASES = {
    "no", "n", "nope", "cancel", "cancel it", "cancel that", "cancel booking",
    "dont book", "do not book", "never mind", "nevermind", "stop", "discard",
}


def _normalise(message: str) -> str:
    text = re.sub(r"[^a-z\s]", "", message.lower().replace("'", ""))
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^(please |ok |okay )", "", text)
    text = re.sub(r"( please| now| thanks| thank you)+$", "", text)
    return text


def is_confirmation(message: str) -> bool:
    return _normalise(message) in _CONFIRM_PHRASES


def is_cancellation(message: str) -> bool:
    return _normalise(message) in _CANCEL_PHRASES


# ---- Formatting + execution -----------------------------------------------
def pending_summary(items: List[PendingBooking]) -> str:
    lines = ["Ready to book (NOT booked yet):"]
    lines += [f"  - {b.label()}" for b in items]
    if len(items) > 1:
        lines.append(f"  Total: Rs.{sum(b.total_price for b in items):,.0f}")
    lines.append("Reply 'confirm' to book, or 'cancel' to discard.")
    return "\n".join(lines)


def execute_pending(session_id: str) -> str:
    """Book every pending item for this session through POST /book."""
    items = pending_bookings.list(session_id)
    if not items:
        return "There's nothing waiting to be booked."

    booked, failed = [], []
    for item in items:
        payload = {
            "item_type": item.item_type,
            "item_id": item.item_id,
            "nights": item.nights,
            "confirmed": True,
            # Same session + same item = same key, so a repeated "confirm"
            # can never create a second booking.
            "idempotency_key": f"chat-{session_id}-{item.item_type}-{item.item_id}-{item.nights}",
        }
        try:
            result = api_post("/book", payload)
            booked.append(f"  - {result['description']} - Rs.{result['price']:,.0f} "
                          f"(booking #{result['id']})")
        except ApiError as exc:
            failed.append(f"  - {item.label()}: {exc}")

    pending_bookings.clear(session_id)
    parts = []
    if booked:
        parts.append("Booked:\n" + "\n".join(booked))
    if failed:
        parts.append("Could not book:\n" + "\n".join(failed))
    return "\n".join(parts)
