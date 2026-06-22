"""Polymarket adapter: a live price feed that simulates fills in paper mode.

For the $100 build this is primarily a cross-venue price feed. It is *not*
wired to place real orders: live trading would require POLYMARKET_LIVE=true
plus a funded Polygon wallet, which this build refuses. But when we are NOT
live (the default), an operator-approved entry is simulated against the live
quote through an internal paper book so a position actually appears — exactly
what you'd expect from dry/paper testing. We never log the wallet key.
"""
from __future__ import annotations

from .base import VenueAdapter
from .paper import PaperVenue
from ..core.schemas import Intent, OrderResult


class PolymarketAdapter(VenueAdapter):
    is_live = False

    def __init__(self, settings, paper_balance: float = 100.0):
        self.settings = settings
        self.enabled = settings.polymarket_enabled
        self.live = settings.polymarket_live
        self._quotes: dict[str, float] = {}
        self.last_markets: list[dict] = []
        self.name = "polymarket"
        # Paper book used to simulate fills when not live. Its quote source is
        # our own live quote cache, so simulated entries fill at the real price.
        venues_cfg = getattr(settings, "venues", {}) or {}
        cfg = venues_cfg.get("venues", {}).get("polymarket", {}) if isinstance(venues_cfg, dict) else {}
        bal = cfg.get("paper_balance", paper_balance)
        self._paper = PaperVenue("polymarket", starting_balance=bal,
                                 quote_source=self.get_quote,
                                 fees=cfg.get("fees", {}), kind="event_contract")

    def set_quote(self, symbol, price):
        self._quotes[symbol] = price

    def refresh_quotes(self, limit: int = 50) -> int:
        """Pull live YES prices from the free public Gamma API into the quote
        cache so cross-venue arbitrage can compare against Kalshi."""
        from ..data.ingest import market_polymarket
        markets = market_polymarket.fetch_markets(limit=limit)
        for m in markets:
            self._quotes[m["symbol"]] = m["price"]
        if markets:
            self.last_markets = markets
        return len(markets)

    def get_balance(self) -> float:
        # When not live we run a simulated paper book; expose its cash so the
        # risk engine sizes against real available capital and reconcile agrees.
        return 0.0 if self.live else self._paper.get_balance()

    def get_positions(self) -> list[dict]:
        return [] if self.live else self._paper.get_positions()

    def get_quote(self, symbol: str) -> float:
        if symbol in self._quotes:
            return self._quotes[symbol]
        raise KeyError(f"no polymarket quote for {symbol}")

    def place_order(self, intent: Intent, idempotency_key: str) -> OrderResult:
        if self.live:
            # Real Polygon execution is intentionally not implemented in this
            # build; the orchestrator surfaces these for manual placement.
            raise RuntimeError("polymarket live trading is not implemented; "
                               "place this order manually")
        # Paper/dry mode: simulate the fill so an approved entry becomes a
        # real (simulated) position.
        return self._paper.place_order(intent, idempotency_key)

    # Settlement support so simulated Polymarket positions can resolve like
    # any other paper venue (feeds P&L + learning).
    def queue_resolution(self, symbol: str, outcome: int) -> None:
        self._paper.queue_resolution(symbol, outcome)

    def get_resolutions(self) -> list[dict]:
        return [] if self.live else self._paper.get_resolutions()

    def settle(self, symbol: str, outcome: int):
        return None if self.live else self._paper.settle(symbol, outcome)

    def cancel(self, order_id: str) -> bool:
        return False

    def get_fills(self) -> list[dict]:
        return [] if self.live else self._paper.get_fills()
