"""Pure, non-LLM risk engine. Agents propose; this disposes.

No function here trusts LLM output to relax a limit. All limits come from
risk.yaml (passed in as a dict). Functions are pure given their inputs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class SizeResult:
    qty: float
    reason: str
    edge: float
    est_cost: float


def fractional_kelly(prob: float, price: float, kelly_fraction: float) -> float:
    """Kelly fraction of bankroll for a binary contract that pays $1 if right.

    Buying YES at `price`: win = (1-price) with prob `prob`, lose `price`
    with prob (1-prob). Kelly f* = (b*p - q) / b, with b = (1-price)/price.
    Returns a *fraction of bankroll*, clamped to [0, 1], scaled by kelly_fraction.
    """
    if price <= 0 or price >= 1:
        return 0.0
    b = (1 - price) / price
    p = prob
    q = 1 - p
    f_star = (b * p - q) / b
    if f_star <= 0:
        return 0.0
    return max(0.0, min(1.0, f_star)) * kelly_fraction


def round_trip_cost(price: float, qty: float, kind: str, fees: dict) -> float:
    """Estimated round-trip cost (entry + exit) in USD."""
    if kind == "event_contract":
        # Kalshi fee per side: ceil(0.07 * contracts * price * (1-price)).
        def kalshi_fee(c, pr):
            return math.ceil(0.07 * c * pr * (1 - pr) * 100) / 100.0
        return kalshi_fee(qty, price) * 2
    else:
        # crypto/stocks: taker fee both sides on notional.
        taker = fees.get("crypto_taker", 0.0025)
        notional = price * qty
        return notional * taker * 2


def estimated_edge(prob: float, price: float, qty: float, kind: str) -> float:
    """Expected gross profit in USD if our prob estimate is right."""
    if kind == "event_contract":
        # EV per contract buying YES = prob*(1-price) - (1-prob)*price = prob - price
        return (prob - price) * qty
    else:
        # treat prob as directional conviction proxy; edge = (prob-0.5)*2 * notional move guess
        return abs(prob - 0.5) * 2 * price * qty * 0.0  # not modeled for non-event mkts


def size(prob: float, price: float, confidence: float, equity: float,
         risk: dict, kind: str = "event_contract", fees: dict | None = None) -> SizeResult:
    """Return a sized position (qty) under all caps, or qty=0 with a reason."""
    fees = fees or {}
    min_conf = risk.get("min_confidence", 0.55)
    if confidence < min_conf:
        return SizeResult(0.0, f"confidence {confidence:.2f} < min {min_conf}", 0.0, 0.0)

    # Directional crypto/stock trades: `prob` is P(asset is higher over the
    # horizon) and `price` is the spot price. Size a long by conviction.
    if kind != "event_contract":
        return _size_directional(prob, price, equity, risk, fees)

    # Coin-flip guard for event contracts.
    band = risk.get("coinflip_band", 0.05)
    is_coinflip = kind == "event_contract" and abs(price - 0.5) < band

    kf = risk.get("kelly_fraction", 0.25)
    frac = fractional_kelly(prob, price, kf)
    if frac <= 0:
        return SizeResult(0.0, "no positive Kelly edge", 0.0, 0.0)

    # Cap by max_position_pct of equity.
    max_pct = risk.get("max_position_pct", 0.35)
    dollar_cap = min(frac, max_pct) * equity

    if kind == "event_contract":
        # whole contracts; price is per-contract cost (0..1 dollars)
        qty = math.floor(dollar_cap / price) if price > 0 else 0
    else:
        qty = dollar_cap / price if price > 0 else 0

    if qty <= 0:
        return SizeResult(0.0, "size rounds to zero under caps", 0.0, 0.0)

    edge = estimated_edge(prob, price, qty, kind)
    cost = round_trip_cost(price, qty, kind, fees)

    # Edge-over-cost gate.
    mult = risk.get("min_edge_multiple", 2.0)
    if is_coinflip:
        mult = max(mult, risk.get("coinflip_min_edge_multiple", 4.0))
    if cost > 0 and edge < mult * cost:
        return SizeResult(0.0,
                          f"edge {edge:.4f} < {mult}x cost {cost:.4f}"
                          + (" (coin-flip)" if is_coinflip else ""),
                          edge, cost)
    if edge <= 0:
        return SizeResult(0.0, "non-positive edge", edge, cost)

    return SizeResult(float(qty), "ok", edge, cost)


def _size_directional(prob: float, spot: float, equity: float,
                      risk: dict, fees: dict) -> SizeResult:
    """Size a long crypto/stock position from a directional probability.

    `prob` = P(asset is higher over the horizon). We only go long when prob
    clears the buy threshold, then map conviction to a bankroll fraction via
    Kelly on the equivalent even-money (price 0.5) bet, cap by max_position_pct,
    and convert dollars to units at spot. Expected edge uses an assumed
    favourable move scaled by conviction; it must clear the cost gate.
    """
    threshold = risk.get("directional_buy_threshold", 0.55)
    if prob < threshold:
        return SizeResult(0.0, f"P(up) {prob:.2f} < buy threshold {threshold}", 0.0, 0.0)
    if spot <= 0:
        return SizeResult(0.0, "no spot price", 0.0, 0.0)

    kf = risk.get("kelly_fraction", 0.25)
    frac = fractional_kelly(prob, 0.5, kf)  # conviction -> bankroll fraction
    if frac <= 0:
        return SizeResult(0.0, "no positive directional edge", 0.0, 0.0)

    max_pct = risk.get("max_position_pct", 0.35)
    dollar_cap = min(frac, max_pct) * equity
    qty = dollar_cap / spot
    if qty <= 0:
        return SizeResult(0.0, "size rounds to zero under caps", 0.0, 0.0)

    notional = qty * spot
    move_pct = risk.get("directional_move_pct", 0.03)
    # Expected favourable $ move: conviction (prob-0.5)*2 in [0,1] x assumed move.
    edge = (prob - 0.5) * 2 * move_pct * notional
    cost = round_trip_cost(spot, qty, "crypto", fees)

    mult = risk.get("min_edge_multiple", 2.0)
    if cost > 0 and edge < mult * cost:
        return SizeResult(0.0, f"edge {edge:.4f} < {mult}x cost {cost:.4f}", edge, cost)
    if edge <= 0:
        return SizeResult(0.0, "non-positive edge", edge, cost)
    return SizeResult(float(qty), "ok", edge, cost)


@dataclass
class ArbResult:
    qty: float          # number of locked pairs
    reason: str
    edge: float         # total locked gross edge (USD), before fees
    est_cost: float     # total round-trip fees (the only "cost" of a true lock)
    lock: bool          # True only if every leg is executable here


def arbitrage(legs, equity: float, risk: dict, fees_by_venue: dict | None = None) -> ArbResult:
    """Size a cross-venue binary arbitrage.

    `legs` are complementary (one YES + one NO on the same event). Cost to lock
    one pair = sum(leg.price); it pays exactly $1, so gross edge/pair = 1 - cost.
    Fees are charged per leg per side. We require gross edge to clear
    `min_edge_multiple` x fees, and cap exposure by max_position_pct of equity.
    """
    fees_by_venue = fees_by_venue or {}
    cost_per_pair = sum(l.price for l in legs)
    gross_edge_per_pair = 1.0 - cost_per_pair
    if gross_edge_per_pair <= 0:
        return ArbResult(0.0, f"no divergence (cost/pair {cost_per_pair:.3f} >= 1)", 0.0, 0.0, False)

    max_pct = risk.get("max_position_pct", 0.35)
    dollar_cap = max_pct * equity
    qty = math.floor(dollar_cap / cost_per_pair) if cost_per_pair > 0 else 0
    if qty <= 0:
        return ArbResult(0.0, "size rounds to zero under caps", 0.0, 0.0, False)

    def leg_fee(leg):
        f = fees_by_venue.get(leg.venue, {})
        if leg.side in ("yes", "no"):
            return math.ceil(0.07 * qty * leg.price * (1 - leg.price) * 100) / 100.0
        return leg.price * qty * f.get("crypto_taker", 0.0025)

    fees = sum(leg_fee(l) for l in legs) * 2  # round trip
    gross_edge = gross_edge_per_pair * qty

    mult = risk.get("min_edge_multiple", 2.0)
    if fees > 0 and gross_edge < mult * fees:
        return ArbResult(0.0, f"edge {gross_edge:.3f} < {mult}x fees {fees:.3f}",
                         gross_edge, fees, False)
    if gross_edge - fees <= 0:
        return ArbResult(0.0, f"net edge {gross_edge - fees:.3f} <= 0 after fees",
                         gross_edge, fees, False)

    lock = all(getattr(l, "executable", True) for l in legs)
    return ArbResult(float(qty), "ok", gross_edge, fees, lock)


def check_limits(intent, state: dict, risk: dict) -> tuple[bool, str]:
    """Hard limit checks on a proposed intent. state has equity, open_positions."""
    equity = state.get("equity", 0.0)
    open_n = state.get("open_positions", 0)

    max_n = risk.get("max_concurrent_positions", 5)
    if open_n >= max_n:
        return False, f"max_concurrent_positions {max_n} reached"

    notional = getattr(intent, "notional", 0.0) or (intent.qty * intent.limit_price)
    max_pct = risk.get("max_position_pct", 0.35)
    if equity > 0 and notional > max_pct * equity + 1e-9:
        return False, f"notional {notional:.2f} exceeds {max_pct:.0%} of equity {equity:.2f}"

    if intent.qty <= 0:
        return False, "non-positive qty"

    return True, "ok"


def kill_switch_tripped(state: dict, risk: dict) -> bool:
    """True if the daily realized-loss limit is breached or HALT is set."""
    if state.get("halt"):
        return True
    realized_day = state.get("realized_pnl_day", 0.0)
    limit = risk.get("daily_loss_limit_usd", 15.0)
    # realized loss is negative; trip when loss magnitude >= limit
    return realized_day <= -abs(limit)
