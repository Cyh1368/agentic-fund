"""Build venue adapters from settings, defaulting everything to paper."""
from __future__ import annotations

from .alpaca import AlpacaAdapter
from .kalshi import KalshiAdapter
from .polymarket import PolymarketAdapter


def build_venues(settings) -> dict:
    cfg = settings.venues.get("venues", {})
    venues = {}
    if cfg.get("alpaca", {}).get("enabled"):
        live = cfg["alpaca"].get("mode") == "live"
        venues["alpaca"] = AlpacaAdapter(settings, live=live)
    if cfg.get("kalshi", {}).get("enabled"):
        live = cfg["kalshi"].get("mode") == "live"
        venues["kalshi"] = KalshiAdapter(settings, live=live)
    # Polymarket is built whenever enabled in YAML *or* via POLYMARKET_ENABLED;
    # it serves as a read-only cross-venue price feed for arbitrage detection.
    if cfg.get("polymarket", {}).get("enabled") or settings.polymarket_enabled:
        venues["polymarket"] = PolymarketAdapter(settings)
    return venues
