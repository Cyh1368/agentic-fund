"""Polymarket adapter: OPTIONAL and READ-ONLY by default.

For the $100 build this is a price feed only (cross-venue comparison). Live
trading requires POLYMARKET_LIVE=true and a funded Polygon wallet; we refuse
to place orders unless explicitly enabled, and we never log the wallet key.
"""
from __future__ import annotations

from .base import VenueAdapter
from ..core.schemas import Intent, OrderResult
from ..data.ingest import market_polymarket


class PolymarketAdapter(VenueAdapter):
    is_live = False

    def __init__(self, settings):
        self.settings = settings
        self.enabled = settings.polymarket_enabled
        self.live = settings.polymarket_live
        self._quotes: dict[str, float] = {}
        self.last_markets: list[dict] = []
        self.name = "polymarket"

    def set_quote(self, symbol, price):
        self._quotes[symbol] = price

    def refresh_quotes(self, limit: int = 50) -> int:
        """Pull live YES prices from the free public Gamma API into the quote
        cache so cross-venue arbitrage can compare against Kalshi."""
        markets = market_polymarket.fetch_markets(limit=limit)
        for m in markets:
            self._quotes[m["symbol"]] = m["price"]
        if markets:
            self.last_markets = markets
        return len(markets)

    def get_balance(self) -> float:
        return 0.0  # read-only

    def get_positions(self) -> list[dict]:
        return []

    def get_quote(self, symbol: str) -> float:
        if symbol in self._quotes:
            return self._quotes[symbol]
        raise KeyError(f"no polymarket quote for {symbol}")

    def place_order(self, intent: Intent, idempotency_key: str) -> OrderResult:
        raise RuntimeError("polymarket is read-only in this build; refusing order")

    def cancel(self, order_id: str) -> bool:
        return False

    def get_fills(self) -> list[dict]:
        return []
