"""twitterapi.io feed: normalization, pagination, cost meter + hard cap."""
from __future__ import annotations

import pytest

from src.data.ingest import twitter as tw


class FakeResp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def _page(n, has_next, cursor=""):
    return FakeResp({
        "tweets": [{"id": f"{cursor}{i}", "text": f"t{i}", "url": "u",
                    "createdAt": "now", "author": {"userName": "elon", "name": "Elon"},
                    "retweetCount": 1, "likeCount": 2, "replyCount": 0, "viewCount": 9,
                    "lang": "en"} for i in range(n)],
        "has_next_page": has_next, "next_cursor": "C2" if has_next else "",
    })


def _client():
    return tw.TwitterClient(api_key="test-key")


def test_normalizes_into_tweet_schema(monkeypatch):
    c = _client()
    monkeypatch.setattr(tw.requests, "get", lambda *a, **k: _page(3, False))
    out = c.search_tweets("AI", max_results=3)
    assert len(out) == 3
    t = out[0]
    assert t.author == "elon" and t.like_count == 2 and t.view_count == 9


def test_paginates_until_max_results(monkeypatch):
    c = _client()
    calls = {"n": 0}

    def fake_get(*a, **k):
        calls["n"] += 1
        # page 1 full (20) w/ next, page 2 full (20) w/ next...
        return _page(20, has_next=True, cursor=f"p{calls['n']}_")
    monkeypatch.setattr(tw.requests, "get", fake_get)
    out = c.search_tweets("AI", max_results=25)
    assert len(out) == 25          # trimmed to request
    assert calls["n"] == 2         # only fetched the 2 pages it needed


def test_cost_meter_counts_returned_posts(monkeypatch):
    c = _client()
    monkeypatch.setattr(tw.requests, "get", lambda *a, **k: _page(20, has_next=True))
    c.search_tweets("AI", max_results=20)
    rep = c.cost_report()
    assert rep["reads"] == 20
    assert abs(rep["estimated_cost_usd"] - 20 * tw.USD_PER_READ) < 1e-9
    assert rep["calls"] == 1


def test_hard_cap_rejected():
    c = _client()
    with pytest.raises(ValueError):
        c.search_tweets("AI", max_results=101)
    with pytest.raises(ValueError):
        c.get_user_tweets("elonmusk", max_results=500)


def test_since_hours_adds_since_time(monkeypatch):
    c = _client()
    captured = {}

    def fake_get(url, params=None, headers=None, timeout=None):
        captured["params"] = params
        captured["headers"] = headers
        return _page(1, False)
    monkeypatch.setattr(tw.requests, "get", fake_get)
    c.search_tweets("BTC", max_results=1, since_hours=6)
    assert "since_time:" in captured["params"]["query"]
    assert captured["headers"]["X-API-Key"] == "test-key"


def test_user_tweets_uses_username_param(monkeypatch):
    c = _client()
    captured = {}

    def fake_get(url, params=None, headers=None, timeout=None):
        captured["url"] = url
        captured["params"] = params
        return _page(2, False)
    monkeypatch.setattr(tw.requests, "get", fake_get)
    c.get_user_tweets("@elonmusk", max_results=2)
    assert captured["url"].endswith("/twitter/user/last_tweets")
    assert captured["params"]["userName"] == "elonmusk"  # @ stripped


def test_missing_key_raises(monkeypatch):
    c = tw.TwitterClient(api_key=None)
    monkeypatch.delenv("TWITTERAPI_IO_KEY", raising=False)
    c.api_key = None
    with pytest.raises(RuntimeError):
        c.search_tweets("AI", max_results=1)


def test_handles_nested_data_tweets(monkeypatch):
    c = _client()
    payload = FakeResp({"data": {"tweets": [{"id": "1", "text": "hi",
                        "author": {"userName": "x"}}]}, "has_next_page": False})
    monkeypatch.setattr(tw.requests, "get", lambda *a, **k: payload)
    out = c.get_user_tweets("x", max_results=5)
    assert len(out) == 1 and out[0].id == "1"
