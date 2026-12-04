import pytest

from app.booking import is_cancellation, is_confirmation


@pytest.mark.parametrize("msg", ["confirm", "Yes", "yes please", "Book both", "book it!",
                                 "OK, go ahead", "please confirm", "Confirm booking."])
def test_confirmations(msg):
    assert is_confirmation(msg)


@pytest.mark.parametrize("msg", ["Book hotel", "find a flight", "yes but cheaper",
                                 "confirm the Delhi flight and also find hotels",
                                 "what is the cancellation policy"])
def test_not_confirmations(msg):
    assert not is_confirmation(msg)


@pytest.mark.parametrize("msg", ["no", "Cancel", "don't book", "never mind"])
def test_cancellations(msg):
    assert is_cancellation(msg)
