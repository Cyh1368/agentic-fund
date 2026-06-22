"""Twitter enrichment is per-event, cost-gated, budget-aware, and per-cycle capped."""
from __future__ import annotations

import types

import pytest

from src.core.orchestrator import Orchestrator
from src.core.schemas import Candidate, Tweet
from src.data.ingest import twitter as tw


@pytest.fixture
def orch(tmp_path):
    from src.data.store import Store
    store = Store(str(tmp_path / "t.db"))
    store.init_db()
    s = types.SimpleNamespace(
        twitter_enabled=True, twitterapi_io_key="k", twitter_max_results=20,
        twitter_since_hours=24, twitter_max_candidates=2, twitter_daily_budget_usd=0.50,
        risk={}, venues={}, arbitrage={},
    )
    o = Orchestrator.__new__(Orchestrator)
    o.s, o.store, o._cycle = s, store, "test"
    o._social_calls_this_cycle = 0
    return o


def _cand(sym="A", market="Will the Fed cut rates"):
    return Candidate(venue="kalshi", symbol=sym, market=market, price=0.4, news=["n"])


def test_enrich_one_attaches_and_records_cost(orch, monkeypatch):
    def fake_search(query, max_results=20, since_hours=None):
        tw.get_client()._record_reads(20, "test")
        return [Tweet(id="1", text="rate cut soon", author="econ")]
    monkeypatch.setattr(tw.get_client(), "search_tweets", fake_search)
    cand = _cand()
    orch._enrich_one(cand)
    assert cand.social and cand.social[0].startswith("@econ")
    assert orch.store.twitter_spend_today()["reads"] == 20


def test_per_cycle_cap(orch, monkeypatch):
    called = {"n": 0}
    monkeypatch.setattr(tw.get_client(), "search_tweets",
                        lambda *a, **k: called.__setitem__("n", called["n"] + 1) or [])
    for i in range(5):
        orch._enrich_one(_cand(sym=f"S{i}"))
    assert called["n"] == 2  # twitter_max_candidates


def test_disabled_does_nothing(orch, monkeypatch):
    orch.s.twitter_enabled = False
    called = {"n": 0}
    monkeypatch.setattr(tw.get_client(), "search_tweets",
                        lambda *a, **k: called.__setitem__("n", called["n"] + 1) or [])
    orch._enrich_one(_cand())
    assert called["n"] == 0


def test_budget_stops_enrichment(orch, monkeypatch):
    orch.store.add_twitter_spend(10000, 1.0)  # over the $0.50 budget
    called = {"n": 0}
    monkeypatch.setattr(tw.get_client(), "search_tweets",
                        lambda *a, **k: called.__setitem__("n", called["n"] + 1) or [])
    orch._enrich_one(_cand())
    assert called["n"] == 0


# ---- event tracking / change detection ----

def test_should_research_new_then_unchanged(orch):
    orch.s.track_price_delta = 0.03
    orch.s.track_revalidate_hours = 6.0
    cand = _cand()
    ih = orch._info_hash(cand)
    do, why = orch._should_research(cand, None, ih)
    assert do and "new event" in why

    # simulate a prior research at the same price + info, fresh timestamp
    orch.store.track_seen(cand.venue, cand.symbol, cand.market, cand.price, ih)
    orch.store.track_research(cand.venue, cand.symbol, 0.4, 0.7)
    prior = orch.store.get_tracked(cand.venue, cand.symbol)
    do, why = orch._should_research(cand, prior, ih)
    assert not do and "unchanged" in why


def test_should_research_on_price_move(orch):
    orch.s.track_price_delta = 0.03
    orch.s.track_revalidate_hours = 6.0
    cand = _cand()
    ih = orch._info_hash(cand)
    orch.store.track_seen(cand.venue, cand.symbol, cand.market, 0.40, ih)
    orch.store.track_research(cand.venue, cand.symbol, 0.40, 0.7)
    prior = orch.store.get_tracked(cand.venue, cand.symbol)
    cand.price = 0.50  # +0.10 move
    do, why = orch._should_research(cand, prior, ih)
    assert do and "price moved" in why


def test_should_research_on_new_info(orch):
    orch.s.track_price_delta = 0.03
    orch.s.track_revalidate_hours = 6.0
    cand = _cand()
    orch.store.track_seen(cand.venue, cand.symbol, cand.market, 0.40, "oldhash")
    orch.store.track_research(cand.venue, cand.symbol, 0.40, 0.7)
    prior = orch.store.get_tracked(cand.venue, cand.symbol)
    do, why = orch._should_research(cand, prior, orch._info_hash(cand))
    assert do and "new information" in why


def test_tweet_truncation():
    long = "x" * 1000
    t = tw._truncate(long)
    assert len(t) <= tw.TWEET_MAX_CHARS + 1 and t.endswith("…")
