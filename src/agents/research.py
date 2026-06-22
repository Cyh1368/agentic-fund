"""ResearchAgent: estimate true probability + confidence with rationale."""
from __future__ import annotations

import json

from .base import BaseAgent
from ..core.schemas import ResearchResult


class ResearchAgent(BaseAgent):
    name = "research"
    tier = "mid"
    output_schema = ResearchResult
    system_prompt = (
        "You are a prediction-market research analyst. Given a market, its "
        "current price (interpreted as the market-implied probability), recent "
        "news, and base rates, estimate the TRUE probability of YES resolving. "
        "Be calibrated and skeptical: most markets are roughly efficient. Only "
        "diverge from the market price when you have a concrete, evidenced "
        "reason. Treat `recent_tweets` as noisy real-time sentiment, not proof — "
        "weight it far below hard news and base rates, and ignore hype. "
        "Report your confidence honestly (low if evidence is thin). "
        "When a `catalyst` and `recent_news` are supplied, treat them as the "
        "edge hypothesis: judge whether this news is genuinely new information "
        "the market price has NOT yet absorbed. If the news is already priced "
        "in or irrelevant, say so and keep your estimate near the market price "
        "with low confidence."
    )

    def build_messages(self, context):
        cand = context["candidate"]
        payload = {
            "market": cand.market,
            "symbol": cand.symbol,
            "venue": cand.venue,
            "market_price": cand.price,
            "cross_venue_price": cand.cross_venue_price,
            "catalyst": cand.catalyst,
            "recent_news": cand.news,
            "recent_tweets": cand.social,
        }
        prior = context.get("prior")
        if prior:
            payload["prior_view"] = prior
        prompt = ("Analyze this opportunity and estimate true probability:\n"
                  + json.dumps(payload, indent=2))
        if prior:
            prompt += ("\n\nYou have analysed this market before (see prior_view), and "
                       "your last decision was '" + str(prior.get("prior_decision")) +
                       "' because: " + str(prior.get("prior_decision_reason")) + ". "
                       "Do NOT start from scratch — build on that. Focus on WHAT CHANGED: "
                       "did the price move toward or away from your prior estimate, and did "
                       "new information justify the move? If nothing material changed, your "
                       "conclusion should stay consistent with last time. A move not "
                       "justified by news is a potential edge; a move that now matches fresh "
                       "evidence means the edge has closed.")
        lessons = context.get("lessons")
        if lessons:
            prompt += "\n\n" + lessons
        return [{"role": "user", "content": prompt}]
