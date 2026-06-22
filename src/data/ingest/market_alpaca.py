"""Alpaca market discovery: latest prices for a configured symbol universe.

Used by the scan phase to surface crypto/stock candidates for directional
trading. Best-effort: a missing credential or a failing feed yields no
candidates rather than raising, so the cycle still runs.
"""
from __future__ import annotations

import requests

DATA_HOST = "https://data.alpaca.markets"

# Human-readable names + sentiment keywords for the Twitter/news enrichment.
_NAMES = {
    "BTC": "Bitcoin", "ETH": "Ethereum", "SOL": "Solana", "DOGE": "Dogecoin",
    "XRP": "XRP", "ADA": "Cardano", "AVAX": "Avalanche", "LTC": "Litecoin",
}


def _headers(settings) -> dict:
    return {
        "APCA-API-KEY-ID": settings.alpaca_key_id or "",
        "APCA-API-SECRET-KEY": settings.alpaca_secret_key or "",
    }


def _name_for(symbol: str) -> str:
    base = symbol.split("/")[0]
    return _NAMES.get(base, base)


def _fetch_crypto(symbols: list[str], settings) -> dict[str, float]:
    if not symbols:
        return {}
    try:
        url = f"{DATA_HOST}/v1beta3/crypto/us/latest/trades"
        r = requests.get(url, headers=_headers(settings),
                         params={"symbols": ",".join(symbols)}, timeout=10)
        r.raise_for_status()
        trades = r.json().get("trades", {})
        return {s: float(t["p"]) for s, t in trades.items() if t.get("p")}
    except Exception:  # noqa: BLE001
        return {}


def _fetch_stocks(symbols: list[str], settings) -> dict[str, float]:
    if not symbols:
        return {}
    try:
        url = f"{DATA_HOST}/v2/stocks/trades/latest"
        r = requests.get(url, headers=_headers(settings),
                         params={"symbols": ",".join(symbols)}, timeout=10)
        r.raise_for_status()
        trades = r.json().get("trades", {})
        return {s: float(t["p"]) for s, t in trades.items() if t.get("p")}
    except Exception:  # noqa: BLE001
        return {}


def fetch_markets(symbols: list[str], settings) -> list[dict]:
    """Return [{symbol, market, price, kind}] for the configured universe.

    `market` is a readable description (also feeds keyword/sentiment matching);
    `kind` is 'crypto' for slash-pairs (BTC/USD) and 'stock' otherwise.
    """
    if not symbols or not (settings.alpaca_key_id and settings.alpaca_secret_key):
        return []
    crypto = [s for s in symbols if "/" in s]
    stocks = [s for s in symbols if "/" not in s]
    prices = {}
    prices.update(_fetch_crypto(crypto, settings))
    prices.update(_fetch_stocks(stocks, settings))

    out = []
    for s in symbols:
        price = prices.get(s)
        if not price or price <= 0:
            continue
        kind = "crypto" if "/" in s else "stock"
        name = _name_for(s)
        out.append({
            "symbol": s,
            "market": f"{name} ({s}) — direction over next hours",
            "price": price,
            "kind": kind,
        })
    return out


# Kept for backwards compatibility (legacy scan-time hook). Returns no quotes;
# discovery now goes through fetch_markets above.
def fetch_quotes(symbols: list[str]) -> dict[str, float]:
    return {}
