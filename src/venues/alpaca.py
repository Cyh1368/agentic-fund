"""Alpaca adapter: stocks + crypto. Defaults to the paper endpoint.

In paper mode this wraps PaperVenue and (if creds present) sources quotes from
the Alpaca paper data API; otherwise it falls back to last-known/limit prices.
Live order placement requires global live preconditions AND is_live.
"""
from __future__ import annotations

import requests

from .base import VenueAdapter
from .paper import PaperVenue
from ..core.schemas import Intent, OrderResult

PAPER_HOST = "https://paper-api.alpaca.markets"
DATA_HOST = "https://data.alpaca.markets"


class AlpacaAdapter(VenueAdapter):
    def __init__(self, settings, live: bool = False):
        self.settings = settings
        self.is_live = live and settings.mode == "live"
        self.base_url = settings.alpaca_base_url or PAPER_HOST
        # Guard: never point at live trading host unless truly live.
        if not self.is_live and "paper-api" not in self.base_url:
            self.base_url = PAPER_HOST
        self.fees = settings.venues.get("venues", {}).get("alpaca", {}).get("fees", {})
        self._paper = PaperVenue("alpaca", starting_balance=100.0,
                                 quote_source=self._live_quote, fees=self.fees,
                                 kind="crypto")
        self.name = "alpaca"

    def _headers(self):
        return {
            "APCA-API-KEY-ID": self.settings.alpaca_key_id or "",
            "APCA-API-SECRET-KEY": self.settings.alpaca_secret_key or "",
        }

    def _live_quote(self, symbol: str) -> float:
        if not (self.settings.alpaca_key_id and self.settings.alpaca_secret_key):
            raise KeyError("no alpaca creds")
        try:
            # crypto latest trade (paper data ok)
            url = f"{DATA_HOST}/v1beta3/crypto/us/latest/trades?symbols={symbol}"
            r = requests.get(url, headers=self._headers(), timeout=10)
            r.raise_for_status()
            return float(r.json()["trades"][symbol]["p"])
        except Exception as e:  # noqa: BLE001
            raise KeyError(f"alpaca quote failed: {e}")

    def get_balance(self) -> float:
        return self._paper.get_balance()

    def get_positions(self) -> list[dict]:
        return self._paper.get_positions()

    def get_quote(self, symbol: str) -> float:
        return self._paper.get_quote(symbol)

    def place_order(self, intent: Intent, idempotency_key: str) -> OrderResult:
        if self.is_live:
            raise RuntimeError("live alpaca order path not enabled in this build")
        return self._paper.place_order(intent, idempotency_key)

    def cancel(self, order_id: str) -> bool:
        return self._paper.cancel(order_id)

    def get_fills(self) -> list[dict]:
        return self._paper.get_fills()

    def set_quote(self, symbol, price):
        self._paper.set_quote(symbol, price)

    def queue_resolution(self, symbol, outcome):
        self._paper.queue_resolution(symbol, outcome)

    def get_resolutions(self) -> list[dict]:
        return self._paper.get_resolutions()

    def settle(self, symbol, outcome):
        return self._paper.settle(symbol, outcome)
