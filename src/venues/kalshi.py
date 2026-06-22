"""Kalshi adapter: event contracts. Defaults to the demo environment.

Demo/paper trading is simulated via PaperVenue with the real Kalshi fee model.
Live (prod) order placement requires global live preconditions AND is_live AND
KALSHI_ENV=prod with RSA auth — intentionally not wired for the $100 build.
"""
from __future__ import annotations

from .base import VenueAdapter
from .paper import PaperVenue
from ..core.schemas import Intent, OrderResult
from ..data.ingest import market_kalshi

DEMO_HOST = "https://demo-api.kalshi.co"
PROD_HOST = "https://api.elections.kalshi.com"


class KalshiAdapter(VenueAdapter):
    def __init__(self, settings, live: bool = False):
        self.settings = settings
        self.env = settings.kalshi_env
        # Only truly live if global live mode AND prod env AND live flag.
        self.is_live = live and settings.mode == "live" and self.env == "prod"
        self.host = PROD_HOST if self.is_live else DEMO_HOST
        self._paper = PaperVenue("kalshi", starting_balance=100.0,
                                 kind="event_contract")
        self.last_markets: list[dict] = []
        self.name = "kalshi"

    def get_balance(self) -> float:
        return self._paper.get_balance()

    def get_positions(self) -> list[dict]:
        return self._paper.get_positions()

    def get_quote(self, symbol: str) -> float:
        return self._paper.get_quote(symbol)

    def set_quote(self, symbol, price):
        self._paper.set_quote(symbol, price)

    def refresh_quotes(self, limit: int = 50) -> int:
        """Seed the paper venue's quote cache from the free public Kalshi market
        data feed, so arbitrage and fills price off real markets."""
        markets = market_kalshi.fetch_markets(limit=limit)
        for m in markets:
            if m.get("symbol"):
                self._paper.set_quote(m["symbol"], m["price"])
        if markets:
            self.last_markets = markets
        return len(markets)

    def place_order(self, intent: Intent, idempotency_key: str) -> OrderResult:
        if self.is_live:
            raise RuntimeError("live kalshi order path not enabled in this build")
        return self._paper.place_order(intent, idempotency_key)

    def cancel(self, order_id: str) -> bool:
        return self._paper.cancel(order_id)

    def get_fills(self) -> list[dict]:
        return self._paper.get_fills()

    def queue_resolution(self, symbol, outcome):
        self._paper.queue_resolution(symbol, outcome)

    def get_resolutions(self) -> list[dict]:
        return self._paper.get_resolutions()

    def settle(self, symbol, outcome):
        return self._paper.settle(symbol, outcome)
