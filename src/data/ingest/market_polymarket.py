"""Polymarket market data via the free, public Gamma API (no auth, read-only).

Endpoint: https://gamma-api.polymarket.com/markets
Each market carries `outcomes` and `outcomePrices` as JSON-encoded strings, e.g.
outcomes='["Yes","No"]', outcomePrices='["0.55","0.45"]'. We normalise binary
markets to a YES probability so they can be compared against Kalshi for
cross-venue arbitrage. Best-effort: returns [] on any failure.
"""
from __future__ import annotations

import json

import requests

GAMMA_HOST = "https://gamma-api.polymarket.com"


def _parse_list(val):
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return []
    return []


def fetch_markets(limit: int = 50, host: str = GAMMA_HOST) -> list[dict]:
    """Active binary markets as [{symbol, market, price, yes, no}].

    `symbol` is the slug/conditionId so configured arbitrage pairs can map to it.
    `price`/`yes` is the YES probability; `no` is 1-YES.
    """
    try:
        r = requests.get(f"{host}/markets",
                         params={"closed": "false", "active": "true",
                                 "limit": limit, "order": "volume", "ascending": "false"},
                         timeout=10)
        r.raise_for_status()
        markets = r.json()
    except Exception:  # noqa: BLE001
        return []

    out: list[dict] = []
    for m in markets if isinstance(markets, list) else []:
        outcomes = [str(o).lower() for o in _parse_list(m.get("outcomes"))]
        prices = _parse_list(m.get("outcomePrices"))
        if "yes" not in outcomes or len(prices) != len(outcomes):
            continue  # only normalise clean binary yes/no markets
        try:
            yes = float(prices[outcomes.index("yes")])
        except (ValueError, IndexError):
            continue
        if not 0.0 < yes < 1.0:
            continue
        symbol = m.get("conditionId") or m.get("slug") or m.get("id")
        if not symbol:
            continue
        out.append({
            "symbol": str(symbol),
            "market": m.get("question", str(symbol)),
            "price": yes, "yes": yes, "no": round(1.0 - yes, 6),
        })
    return out
