"""Candidate ingestion orchestration + deterministic fixture injection.

A fixtures file (JSON) can inject known candidates and quotes so the full
pipeline runs deterministically without waiting for a real market event.
Set the env var TRADING_FIXTURES=/path/to/fixtures.json.
"""
from __future__ import annotations

import json
import os
import re

from ..core.schemas import Candidate
from .ingest.news import fetch_news
from .ingest import market_kalshi

# Words too common to signal a real news<->market connection.
_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "will",
    "be", "is", "are", "by", "at", "with", "this", "that", "from", "as",
    "it", "its", "than", "more", "less", "over", "under", "up", "down",
    "yes", "no", "market", "price", "before", "after", "above", "below",
}


def _tokens(text: str) -> set[str]:
    return {
        w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(w) > 2 and w not in _STOPWORDS
    }


def match_news(market: str, news: list[str], top: int = 3) -> tuple[list[str], str | None, int]:
    """Match headlines to a market by keyword overlap.

    Returns (relevant_headlines, best_headline_as_catalyst, overlap_score).
    This is what turns generic news into a *per-market* signal: only news
    that shares meaningful keywords with the market question is attached,
    and the strongest match becomes the candidate's catalyst.
    """
    mkt_tokens = _tokens(market)
    scored: list[tuple[int, str]] = []
    for item in news:
        overlap = len(mkt_tokens & _tokens(item))
        if overlap > 0:
            scored.append((overlap, item))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return [], None, 0
    headlines = [h for _, h in scored[:top]]
    return headlines, scored[0][1], scored[0][0]


def load_fixtures(path: str | None = None) -> dict:
    path = path or os.environ.get("TRADING_FIXTURES")
    if not path or not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def scan_candidates(settings, max_candidates: int = 5,
                    focus_symbols: list[str] | None = None) -> list[Candidate]:
    """Surface candidate opportunities. Prefers fixtures when present.

    `focus_symbols` are markets the operator explicitly asked to look into: they
    are merged into the scan universe and always surfaced (never truncated)."""
    focus = list(focus_symbols or [])
    fx = load_fixtures()
    if fx.get("candidates"):
        return [Candidate(**c) for c in fx["candidates"]][:max_candidates]

    # Discovery loop: pull markets, then let NEWS decide which ones are
    # interesting. A market with a fresh, on-topic catalyst is where edge
    # is most likely to exist (the market may not have repriced yet), so we
    # attach only the matching headlines and prioritise news-backed markets.
    # Each venue is surfaced only when `scan: true` in venues.yaml — Kalshi and
    # Polymarket trading are disabled for now; Alpaca directional trading is on.
    news = fetch_news(settings.news_rss_feeds)
    vcfg = settings.venues.get("venues", {}) if isinstance(settings.venues, dict) else {}
    scored: list[tuple[int, Candidate]] = []

    if vcfg.get("kalshi", {}).get("scan", False):
        for m in market_kalshi.fetch_markets(limit=max_candidates * 4):
            relevant, catalyst, score = match_news(m["market"], news)
            scored.append((score, Candidate(
                venue="kalshi", symbol=m["symbol"], market=m["market"],
                price=m["price"], kind="event_contract",
                news=relevant, catalyst=catalyst,
            )))

    # Polymarket is a real, free price feed; surface its markets as research
    # candidates too. It's read-only, so any edge found there routes to manual
    # execution (handled at the gate) rather than an auto order.
    pcfg = vcfg.get("polymarket", {})
    if ((getattr(settings, "polymarket_enabled", False) or pcfg.get("enabled"))
            and pcfg.get("scan", False)):
        from .ingest import market_polymarket
        for m in market_polymarket.fetch_markets(limit=max_candidates * 4):
            relevant, catalyst, score = match_news(m["market"], news)
            scored.append((score, Candidate(
                venue="polymarket", symbol=m["symbol"], market=m["market"],
                price=m["price"], kind="event_contract",
                news=relevant, catalyst=catalyst,
            )))

    # Alpaca directional candidates (crypto/stocks). These are priced at spot;
    # the research agent predicts direction (P(up)) from Twitter + news, and the
    # risk engine sizes a long via the directional path.
    acfg = vcfg.get("alpaca", {})
    if acfg.get("enabled") and acfg.get("scan", False):
        from .ingest import market_alpaca
        # Operator focus symbols join the configured universe (deduped).
        universe = list(dict.fromkeys((acfg.get("symbols") or []) + focus))
        if universe:
            for m in market_alpaca.fetch_markets(universe, settings):
                relevant, catalyst, score = match_news(m["market"], news)
                scored.append((score, Candidate(
                    venue="alpaca", symbol=m["symbol"], market=m["market"],
                    price=m["price"], kind=m["kind"],
                    news=relevant, catalyst=catalyst,
                )))

    # Highest news-overlap first; markets with no catalyst fall to the back.
    scored.sort(key=lambda x: x[0], reverse=True)
    chosen = [c for _, c in scored[:max_candidates]]
    # Guarantee operator focus markets are surfaced even if ranking truncates them.
    if focus:
        have = {c.symbol for c in chosen}
        for _, c in scored:
            if c.symbol in focus and c.symbol not in have:
                chosen.append(c); have.add(c.symbol)
    return chosen


def fixture_quotes() -> dict[str, float]:
    fx = load_fixtures()
    return fx.get("quotes", {})


def fixture_outcomes() -> list[dict]:
    """Deterministic settlements: [{"symbol": ..., "outcome": 0|1}, ...]."""
    fx = load_fixtures()
    return fx.get("outcomes", [])


def fixture_arbitrage() -> list[dict]:
    """Deterministic arbitrage pairs for tests (same shape as arbitrage.yaml)."""
    fx = load_fixtures()
    return fx.get("arbitrage", [])
