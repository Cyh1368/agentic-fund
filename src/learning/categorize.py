"""Cheap keyword classifier so the agent can reason about *kinds* of markets.

Used by the third learning channel: mining systematic misjudgement/over-rejection
by category. Deliberately simple and dependency-free; first matching category wins.
"""
from __future__ import annotations

CATEGORIES = {
    "crypto": ["bitcoin", "btc", "ethereum", "eth", "solana", "sol", "crypto",
               "coin", "token", "dogecoin", "xrp"],
    "economy": ["fed", "interest rate", "rate cut", "rate hike", "inflation",
                "cpi", "gdp", "recession", "jobs", "unemployment", "tariff"],
    "geopolitics": ["hormuz", "strait", "war", "iran", "israel", "ukraine", "russia",
                    "ceasefire", "ships", "transit", "military", "nuclear", "gaza", "nato"],
    "politics": ["election", "president", "senate", "governor", "starmer", "trump",
                 "biden", "resign", "resignation", "poll", "vote", "parliament", "leader"],
    "sports": ["world cup", "fifa", "nba", "nfl", "mlb", "match", "champion",
               "eliminated", "playoff", "tournament", "super bowl", "olympic"],
    "weather": ["temp", "temperature", "hurricane", "rain", "snow", "heat", "weather",
                "storm", "climate"],
    "celebrity": ["divorce", "wedding", "baby", "robbie", "kardashian", "celebrity",
                  "engaged", "dating"],
}


def categorize(title: str) -> str:
    t = (title or "").lower()
    for cat, kws in CATEGORIES.items():
        if any(kw in t for kw in kws):
            return cat
    return "other"


def reason_theme(reason: str) -> str:
    """Collapse a rejection reason into a coarse theme for pattern aggregation."""
    r = (reason or "").lower()
    if "confidence" in r:
        return "low confidence"
    if "kelly" in r or "edge" in r:
        return "no edge over cost"
    if "priced" in r:
        return "already priced in"
    if "critic" in r:
        return "critic red-team"
    if "limit" in r or "notional" in r:
        return "risk limit"
    return "other"
