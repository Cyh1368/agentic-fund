"""Alpaca quote ingestion (paper data). Best-effort placeholder."""
from __future__ import annotations


def fetch_quotes(symbols: list[str]) -> dict[str, float]:
    # Paper data wiring lives in the AlpacaAdapter; this module is a hook for
    # scan-time quote enrichment. Returns empty by default.
    return {}
