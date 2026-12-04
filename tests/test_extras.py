from app.agent import _friendly_model_error, describe_pending, reset_session
from app.booking import PendingBooking, pending_bookings


def test_friendly_errors():
    assert "no cloud credits" in _friendly_model_error(Exception("status code: 402"))
    assert "rejected OLLAMA_API_KEY" in _friendly_model_error(Exception("401 Unauthorized"))
    assert "usage limit" in _friendly_model_error(Exception("429 Too Many Requests"))
    assert "internet" in _friendly_model_error(ConnectionError("Connect failed"))
    assert "something went wrong" in _friendly_model_error(ValueError("boom"))


def test_pending_and_reset():
    pending_bookings.propose("x1", PendingBooking("flight", 3, "SpiceJet Delhi->Goa", 3900.0))
    assert "SpiceJet" in describe_pending("x1") and "confirm" in describe_pending("x1")
    reset_session("x1")
    assert describe_pending("x1") == "Nothing is waiting to be booked."


def test_pending_expires():
    from app.booking import PendingBookings
    store = PendingBookings(ttl_seconds=0)
    store.propose("x2", PendingBooking("hotel", 1, "Beachside Inn", 1800.0))
    import time; time.sleep(0.01)
    assert store.list("x2") == []


def test_doctor_runs_without_crashing(capsys, monkeypatch):
    import sys
    from app import doctor
    monkeypatch.setattr(sys, "argv", ["doctor", "--no-llm"])
    doctor.main()
    out = capsys.readouterr().out
    import os
    assert ".env API_KEY" in out
    assert os.environ["API_KEY"] not in out and os.environ["OLLAMA_API_KEY"] not in out
