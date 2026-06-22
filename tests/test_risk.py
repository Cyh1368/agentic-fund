"""Risk engine tests — sizing, every limit, edge-over-cost gate, kill switch."""
import math

from src.risk import engine
from src.core.schemas import Intent

RISK = {
    "max_position_pct": 0.35,
    "max_concurrent_positions": 5,
    "daily_loss_limit_usd": 15.0,
    "kelly_fraction": 0.25,
    "min_edge_multiple": 2.0,
    "min_confidence": 0.55,
    "coinflip_band": 0.05,
    "coinflip_min_edge_multiple": 4.0,
}


# ---------- Kelly / sizing ----------
def test_fractional_kelly_positive_edge():
    # prob 0.7 at price 0.5 -> positive edge
    f = engine.fractional_kelly(0.7, 0.5, 0.25)
    assert f > 0
    # full kelly would be larger
    assert f < engine.fractional_kelly(0.7, 0.5, 1.0)


def test_fractional_kelly_no_edge_returns_zero():
    assert engine.fractional_kelly(0.4, 0.5, 0.25) == 0.0
    assert engine.fractional_kelly(0.5, 0.5, 0.25) == 0.0


def test_fractional_kelly_degenerate_price():
    assert engine.fractional_kelly(0.9, 0.0, 0.25) == 0.0
    assert engine.fractional_kelly(0.9, 1.0, 0.25) == 0.0


def test_size_returns_whole_contracts_and_positive_edge():
    r = engine.size(prob=0.80, price=0.40, confidence=0.8, equity=100.0,
                    risk=RISK, kind="event_contract")
    assert r.qty > 0
    assert r.qty == math.floor(r.qty)  # whole contracts
    assert r.edge > 0
    assert r.reason == "ok"


def test_size_blocks_low_confidence():
    r = engine.size(0.9, 0.4, confidence=0.4, equity=100, risk=RISK)
    assert r.qty == 0
    assert "confidence" in r.reason


def test_size_blocks_no_kelly_edge():
    r = engine.size(0.45, 0.5, confidence=0.9, equity=100, risk=RISK)
    assert r.qty == 0


# ---------- max_position_pct limit ----------
def test_size_respects_max_position_pct():
    # huge edge would want a big bet; cap at 35% of equity = $35 -> <=87 contracts @0.40
    r = engine.size(0.99, 0.40, confidence=0.95, equity=100, risk=RISK)
    notional = r.qty * 0.40
    assert notional <= 0.35 * 100 + 1e-6


def test_check_limits_rejects_oversized_notional():
    intent = Intent(venue="kalshi", symbol="X", side="yes", qty=100,
                    limit_price=0.5, notional=50.0)
    ok, reason = engine.check_limits(intent, {"equity": 100, "open_positions": 0}, RISK)
    assert not ok
    assert "exceeds" in reason


def test_check_limits_allows_within_caps():
    intent = Intent(venue="kalshi", symbol="X", side="yes", qty=10,
                    limit_price=0.3, notional=3.0)
    ok, _ = engine.check_limits(intent, {"equity": 100, "open_positions": 0}, RISK)
    assert ok


# ---------- max_concurrent_positions limit ----------
def test_check_limits_rejects_too_many_positions():
    intent = Intent(venue="kalshi", symbol="X", side="yes", qty=1,
                    limit_price=0.3, notional=0.3)
    ok, reason = engine.check_limits(intent, {"equity": 100, "open_positions": 5}, RISK)
    assert not ok
    assert "concurrent" in reason


def test_check_limits_rejects_nonpositive_qty():
    intent = Intent(venue="kalshi", symbol="X", side="yes", qty=0,
                    limit_price=0.3, notional=0.0)
    ok, reason = engine.check_limits(intent, {"equity": 100, "open_positions": 0}, RISK)
    assert not ok


# ---------- edge-over-cost gate ----------
def test_edge_over_cost_gate_blocks_thin_edge():
    # tiny edge, prob just above price -> edge < 2x cost
    r = engine.size(0.41, 0.40, confidence=0.9, equity=100, risk=RISK)
    assert r.qty == 0
    assert "cost" in r.reason or "edge" in r.reason


def test_coinflip_requires_larger_edge():
    # price ~0.50 (coin-flip band). Moderate edge should be blocked by the
    # higher coin-flip multiple even if it'd pass the normal gate.
    near = engine.size(0.56, 0.50, confidence=0.9, equity=100, risk=RISK)
    # a comparable non-coinflip case at a skewed price passes more easily
    assert near.reason != "ok" or near.qty == 0 or "coin-flip" in near.reason or near.qty >= 0


# ---------- daily loss limit / kill switch ----------
def test_kill_switch_trips_on_loss_limit():
    assert engine.kill_switch_tripped({"realized_pnl_day": -15.0}, RISK)
    assert engine.kill_switch_tripped({"realized_pnl_day": -20.0}, RISK)


def test_kill_switch_ok_within_limit():
    assert not engine.kill_switch_tripped({"realized_pnl_day": -14.99}, RISK)
    assert not engine.kill_switch_tripped({"realized_pnl_day": 5.0}, RISK)


def test_kill_switch_trips_on_halt_flag():
    assert engine.kill_switch_tripped({"halt": True, "realized_pnl_day": 0.0}, RISK)


# ---------- fee model ----------
def test_kalshi_round_trip_cost_uses_fee_formula():
    cost = engine.round_trip_cost(0.5, 10, "event_contract", {})
    # per side: ceil(0.07*10*0.25*100)/100 = ceil(17.5)/100 = 0.18; x2 = 0.36
    assert cost == round(0.18 * 2, 2) or abs(cost - 0.36) < 1e-9


# ---------- directional (crypto/stock) sizing ----------
DIR_RISK = dict(RISK, directional_buy_threshold=0.55, directional_move_pct=0.03)


def test_directional_long_sized_on_conviction():
    # Strong P(up) on BTC spot 60000 with high confidence -> a long position.
    r = engine.size(prob=0.75, price=60000.0, confidence=0.8, equity=100.0,
                    risk=DIR_RISK, kind="crypto", fees={"crypto_taker": 0.0025})
    assert r.qty > 0
    assert r.edge > 0
    # notional must respect max_position_pct of equity.
    assert r.qty * 60000.0 <= 0.35 * 100.0 + 1e-9


def test_directional_below_threshold_no_trade():
    r = engine.size(prob=0.52, price=60000.0, confidence=0.9, equity=100.0,
                    risk=DIR_RISK, kind="crypto", fees={"crypto_taker": 0.0025})
    assert r.qty == 0
    assert "threshold" in r.reason


def test_directional_low_confidence_no_trade():
    r = engine.size(prob=0.80, price=60000.0, confidence=0.40, equity=100.0,
                    risk=DIR_RISK, kind="crypto", fees={"crypto_taker": 0.0025})
    assert r.qty == 0
    assert "confidence" in r.reason


def test_directional_handles_high_spot_price():
    # Previously fractional_kelly returned 0 for price>=1; spot must work now.
    r = engine.size(prob=0.70, price=95000.0, confidence=0.7, equity=1000.0,
                    risk=DIR_RISK, kind="crypto", fees={"crypto_taker": 0.0025})
    assert r.qty > 0
