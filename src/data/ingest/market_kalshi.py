"""Kalshi market data via the free, public REST API (no auth needed to read).

Market *data* (listings, bid/ask) is public; only order placement needs creds.
We default to the public host for real markets and fall back to the demo host.
Best-effort: returns [] on failure. Prices are normalised to a YES probability;
when both sides of the book are present we use the mid and report the spread.
"""
from __future__ import annotations

import requests

PUBLIC_HOST = "https://api.elections.kalshi.com"
DEMO_HOST = "https://demo-api.kalshi.co"


def fetch_markets(limit: int = 20, host: str = PUBLIC_HOST) -> list[dict]:
    # Most listed markets have no live book; page deep enough to find `limit`
    # markets that are actually quoted, then trim.
    page = min(1000, max(limit * 20, 200))
    for h in (host, DEMO_HOST if host != DEMO_HOST else None):
        if h is None:
            break
        out = _fetch(h, page)
        if out:
            return out[:limit]
    return []


def _fetch(host: str, page: int) -> list[dict]:
    try:
        r = requests.get(f"{host}/trade-api/v2/markets",
                         params={"limit": page, "status": "open"}, timeout=10)
        r.raise_for_status()
        markets = r.json().get("markets", [])
    except Exception:  # noqa: BLE001
        return []

    out: list[dict] = []
    for m in markets:
        bid, ask = m.get("yes_bid"), m.get("yes_ask")
        # cents -> probability; mid when both sides quote, one side if only one,
        # else fall back to last traded price.
        if bid is not None and ask is not None:
            price = (bid + ask) / 200.0
            spread = (ask - bid) / 100.0
        elif bid is not None or ask is not None:
            price = (bid if bid is not None else ask) / 100.0
            spread = None
        elif m.get("last_price") is not None:
            price = m["last_price"] / 100.0
            spread = None
        else:
            continue
        out.append({
            "symbol": m.get("ticker"),
            "market": m.get("title", m.get("ticker")),
            "price": price, "spread": spread,
            "volume": m.get("volume"),
        })
    return out
