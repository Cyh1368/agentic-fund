"""Free market-data feeds (Kalshi + Polymarket) parse + wire into adapters."""
from __future__ import annotations

import types

from src.data.ingest import market_kalshi, market_polymarket


class FakeResp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_polymarket_normalises_binary_yes(monkeypatch):
    payload = [
        {"conditionId": "0xabc", "question": "Will X happen?",
         "outcomes": '["Yes", "No"]', "outcomePrices": '["0.62", "0.38"]'},
        {"slug": "non-binary", "question": "Who wins?",   # skipped: no Yes/No
         "outcomes": '["A", "B", "C"]', "outcomePrices": '["0.3","0.3","0.4"]'},
    ]
    monkeypatch.setattr(market_polymarket.requests, "get", lambda *a, **k: FakeResp(payload))
    out = market_polymarket.fetch_markets()
    assert len(out) == 1
    assert out[0]["symbol"] == "0xabc"
    assert out[0]["yes"] == 0.62 and out[0]["no"] == 0.38


def test_polymarket_empty_on_error(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("network down")
    monkeypatch.setattr(market_polymarket.requests, "get", boom)
    assert market_polymarket.fetch_markets() == []


def test_kalshi_uses_mid_and_reports_spread(monkeypatch):
    payload = {"markets": [
        {"ticker": "K1", "title": "Market one", "yes_bid": 40, "yes_ask": 44, "volume": 100},
        {"ticker": "K2", "title": "Market two", "yes_bid": 55},  # one-sided
    ]}
    monkeypatch.setattr(market_kalshi.requests, "get", lambda *a, **k: FakeResp(payload))
    out = market_kalshi.fetch_markets()
    assert out[0]["symbol"] == "K1"
    assert abs(out[0]["price"] - 0.42) < 1e-9      # mid of 0.40/0.44
    assert abs(out[0]["spread"] - 0.04) < 1e-9
    assert out[1]["price"] == 0.55 and out[1]["spread"] is None


def test_polymarket_adapter_refresh_seeds_quotes(monkeypatch):
    monkeypatch.setattr(market_polymarket, "fetch_markets",
                        lambda **k: [{"symbol": "0xabc", "market": "Q", "price": 0.7,
                                      "yes": 0.7, "no": 0.3}])
    from src.venues.polymarket import PolymarketAdapter
    s = types.SimpleNamespace(polymarket_enabled=True, polymarket_live=False)
    a = PolymarketAdapter(s)
    assert a.refresh_quotes() == 1
    assert a.get_quote("0xabc") == 0.7
    assert a.last_markets[0]["symbol"] == "0xabc"
