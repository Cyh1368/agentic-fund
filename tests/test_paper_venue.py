"""Paper venue: fills, fee model, idempotency, balance accounting."""
from src.venues.paper import PaperVenue
from src.venues.base import kalshi_fee
from src.core.schemas import Intent


def make_intent(qty=10, price=0.40, side="yes", kind="event_contract"):
    return Intent(venue="kalshi", symbol="TEST", side=side, qty=qty,
                  limit_price=price, kind=kind)


def test_fill_records_and_updates_balance():
    v = PaperVenue("kalshi", starting_balance=100.0)
    v.set_quote("TEST", 0.40)
    intent = make_intent()
    res = v.place_order(intent, "idem-1")
    assert res.status == "filled"
    # cost = 0.40*10 + fee
    fee = kalshi_fee(10, 0.40)
    assert abs(v.get_balance() - (100.0 - (0.40 * 10 + fee))) < 1e-9
    assert res.fee == fee


def test_idempotency_no_double_fill():
    v = PaperVenue("kalshi", starting_balance=100.0)
    v.set_quote("TEST", 0.40)
    intent = make_intent()
    r1 = v.place_order(intent, "idem-x")
    bal_after = v.get_balance()
    r2 = v.place_order(intent, "idem-x")  # same key
    assert r1.order_id == r2.order_id
    assert v.get_balance() == bal_after  # not charged twice


def test_insufficient_balance_rejected():
    v = PaperVenue("kalshi", starting_balance=1.0)
    v.set_quote("TEST", 0.40)
    res = v.place_order(make_intent(qty=100), "idem-2")
    assert res.status == "rejected"
    assert "balance" in res.reason


def test_fee_matches_kalshi_formula():
    v = PaperVenue("kalshi", starting_balance=100.0)
    v.set_quote("TEST", 0.5)
    res = v.place_order(make_intent(qty=10, price=0.5), "idem-3")
    # ceil(0.07*10*0.5*0.5*100)/100 = ceil(17.5)/100 = 0.18
    assert res.fee == 0.18


def test_positions_reported():
    v = PaperVenue("kalshi", starting_balance=100.0)
    v.set_quote("TEST", 0.40)
    v.place_order(make_intent(qty=5), "idem-4")
    pos = v.get_positions()
    assert len(pos) == 1
    assert pos[0]["symbol"] == "TEST"
    assert pos[0]["qty"] == 5
