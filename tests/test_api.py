from tests.conftest import needs_db

pytestmark = needs_db
KEY = {"X-API-Key": "test-api-key-0123456789"}


def _book(client, **overrides):
    body = {"item_type": "flight", "item_id": 1, "confirmed": True,
            "idempotency_key": "test-key-" + str(overrides.pop("suffix", "a"))}
    body.update(overrides)
    return client.post("/book", json=body, headers=KEY)


def test_health_is_public(api_client):
    assert api_client.get("/health").json() == {"status": "ok"}


def test_auth_required(api_client):
    assert api_client.get("/flights").status_code == 401
    assert api_client.get("/flights", headers={"X-API-Key": "wrong"}).status_code == 401
    assert api_client.get("/bookings").status_code == 401


def test_search_and_wildcard_injection(api_client):
    goa = api_client.get("/flights", params={"city_from": "delhi", "city_to": "GOA"}, headers=KEY).json()
    assert len(goa) == 4 and goa[0]["price"] == 3900.0
    assert api_client.get("/flights", params={"city_from": "%"}, headers=KEY).json() == []


def test_get_one(api_client):
    assert api_client.get("/hotels/1", headers=KEY).json()["name"] == "Beachside Inn"
    assert api_client.get("/hotels/9999", headers=KEY).status_code == 404


def test_booking_rules(api_client):
    assert _book(api_client, confirmed=False, suffix="u1").status_code == 400
    assert _book(api_client, item_type="car", suffix="u2").status_code == 422
    assert _book(api_client, idempotency_key="x").status_code == 422

    first = _book(api_client, suffix="idem1")
    again = _book(api_client, suffix="idem1")
    assert first.status_code == 200 and again.json()["id"] == first.json()["id"]
    assert _book(api_client, item_id=2, suffix="idem1").status_code == 409


def test_hotel_nights_price_from_db(api_client):
    r = _book(api_client, item_type="hotel", item_id=1, nights=3, suffix="hotel3")
    assert r.json()["price"] == 1800.0 * 3 and r.json()["nights"] == 3


def test_rag_search(api_client):
    from app.database_pgvector import search_documents
    assert "IndiGo" in search_documents("IndiGo baggage allowance", k=1)[0]
