from app.router import route

ALL = ["flight", "hotel", "rag"]


def test_flight_only():
    assert route("Find cheapest flight from Delhi to Goa") == ["flight"]


def test_hotel_only():
    assert route("Book hotel in Goa for 2 nights") == ["hotel"]


def test_rag_only():
    assert route("What's baggage policy?") == ["rag"]


def test_whole_words_only():
    # "butterfly" must not match "fly", "mushroom" must not match "room"
    assert route("tell me about butterfly mushroom") == ALL  # nothing matched -> all


def test_multi_domain():
    assert route("flight to Goa and somewhere to sleep") == ["flight", "hotel"]


def test_trip_planning_gets_everything():
    assert route("plan a trip to Jaipur") == ALL


def test_followup_without_keywords_gets_everything():
    assert route("Book both") == ALL
