"""Cross-venue arbitrage: detection (pure) + sizing/gate (risk engine)."""
from __future__ import annotations

from src.data.ingest.arbitrage import compute_arbitrage, propose_pairs
from src.risk import engine as risk_engine

PAIRS = [{"id": "evt1", "event": "Same event?",
          "legs": [{"venue": "kalshi", "symbol": "K1"},
                   {"venue": "polymarket", "symbol": "P1"}]}]


def _quotes(mapping):
    return lambda v, s: mapping.get((v, s))


def test_detects_divergence_and_picks_cheap_yes_dear_no():
    c = compute_arbitrage(PAIRS, _quotes({("kalshi", "K1"): 0.40, ("polymarket", "P1"): 0.55}),
                          exec_by_venue={"kalshi": True, "polymarket": False})
    assert len(c) == 1
    arb = c[0]
    assert arb.kind == "arbitrage"
    # buy YES on the cheap venue (kalshi 0.40), NO on the dear one (polymarket).
    yes, no = arb.legs
    assert yes.venue == "kalshi" and yes.side == "yes" and yes.price == 0.40
    assert no.venue == "polymarket" and no.side == "no" and abs(no.price - 0.45) < 1e-9
    # cost to lock = 0.40 + 0.45 = 0.85; edge per pair = 0.15.
    assert abs(arb.price - 0.85) < 1e-9
    assert yes.executable is True and no.executable is False  # polymarket read-only


def test_ignores_gaps_below_threshold():
    c = compute_arbitrage(PAIRS, _quotes({("kalshi", "K1"): 0.50, ("polymarket", "P1"): 0.51}),
                          exec_by_venue={"kalshi": True, "polymarket": True},
                          min_divergence=0.03)
    assert c == []


def test_needs_two_live_quotes():
    c = compute_arbitrage(PAIRS, _quotes({("kalshi", "K1"): 0.40}),  # polymarket missing
                          exec_by_venue={"kalshi": True, "polymarket": False})
    assert c == []


def test_arbitrage_sizing_locks_when_all_executable():
    c = compute_arbitrage(PAIRS, _quotes({("kalshi", "K1"): 0.40, ("polymarket", "P1"): 0.60}),
                          exec_by_venue={"kalshi": True, "polymarket": True})
    res = risk_engine.arbitrage(c[0].legs, equity=100.0,
                                risk={"max_position_pct": 0.35, "min_edge_multiple": 2.0})
    assert res.qty > 0
    assert res.lock is True
    assert res.edge > 0


def test_arbitrage_not_lock_when_a_leg_unexecutable():
    c = compute_arbitrage(PAIRS, _quotes({("kalshi", "K1"): 0.40, ("polymarket", "P1"): 0.60}),
                          exec_by_venue={"kalshi": True, "polymarket": False})
    res = risk_engine.arbitrage(c[0].legs, equity=100.0,
                                risk={"max_position_pct": 0.35, "min_edge_multiple": 2.0})
    assert res.qty > 0 and res.lock is False


def test_arbitrage_rejected_when_edge_below_fee_multiple():
    # tiny 0.04 divergence -> edge too small vs the fee floor.
    c = compute_arbitrage(PAIRS, _quotes({("kalshi", "K1"): 0.48, ("polymarket", "P1"): 0.52}),
                          exec_by_venue={"kalshi": True, "polymarket": True})
    res = risk_engine.arbitrage(c[0].legs, equity=10.0,
                                risk={"max_position_pct": 0.35, "min_edge_multiple": 4.0})
    assert res.qty == 0


def test_propose_pairs_matches_by_title():
    mbv = {"kalshi": [{"symbol": "K1", "market": "Will Bitcoin close above 100k by year end"}],
           "polymarket": [{"symbol": "P1", "market": "Bitcoin above 100k end of year"}]}
    pairs = propose_pairs(mbv, min_overlap=3)
    assert pairs and pairs[0]["legs"][0]["symbol"] == "K1"
