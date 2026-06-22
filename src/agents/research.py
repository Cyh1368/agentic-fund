"""ResearchAgent: estimate probability + confidence with rationale.

Two modes, selected by candidate kind:
- event_contract: estimate the TRUE probability of YES resolving.
- crypto/stock (directional): estimate P(asset is HIGHER over the horizon),
  using real-time social sentiment (Twitter) as the PRIMARY signal alongside
  news and recent price action.
"""
from __future__ import annotations

import json

from .base import BaseAgent
from ..core.schemas import ResearchResult

_EVENT_PROMPT = (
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

_DIRECTIONAL_PROMPT = (
    "You are a short-horizon crypto/stock momentum analyst. Estimate the "
    "probability that the asset's price will be HIGHER than its current spot "
    "price over the next several hours. Report this as `prob_estimate` in "
    "[0,1] (0.5 = no directional edge, >0.5 = expect up, <0.5 = expect down). "
    "Your PRIMARY signal is `recent_tweets`: real-time social sentiment and "
    "attention drive short-term moves in crypto and momentum stocks. Read the "
    "tweets for direction, intensity, and whether attention is rising or "
    "fading. Use `recent_news` as a secondary confirmation/contradiction. "
    "Be calibrated: thin, mixed, or stale chatter means stay near 0.5 with LOW "
    "confidence. A clear, fresh, one-sided surge of credible sentiment (not "
    "obvious shills/spam) backed by news justifies a confident directional "
    "call. Ignore hype, giveaways, and bot spam. Markets are largely efficient, "
    "so only diverge from 0.5 when the signal is genuinely informative."
)


class ResearchAgent(BaseAgent):
    name = "research"
    tier = "mid"
    output_schema = ResearchResult
    system_prompt = _EVENT_PROMPT

    @staticmethod
    def _is_directional(cand) -> bool:
        return getattr(cand, "kind", "event_contract") in ("crypto", "stock")

    def run(self, context):
        cand = context["candidate"]
        # Select the framing for this candidate without mutating the class.
        self.system_prompt = (_DIRECTIONAL_PROMPT if self._is_directional(cand)
                              else _EVENT_PROMPT)
        return super().run(context)

    def build_messages(self, context):
        cand = context["candidate"]
        directional = self._is_directional(cand)
        payload = {
            "market": cand.market,
            "symbol": cand.symbol,
            "venue": cand.venue,
            "catalyst": cand.catalyst,
            "recent_news": cand.news,
            "recent_tweets": cand.social,
        }
        if directional:
            payload["spot_price"] = cand.price
            payload["task"] = ("Estimate P(price is higher over the next several "
                               "hours) as prob_estimate in [0,1].")
        else:
            payload["market_price"] = cand.price
            payload["cross_venue_price"] = cand.cross_venue_price
        prior = context.get("prior")
        if prior:
            payload["prior_view"] = prior
        history = context.get("history")
        if history:
            payload["event_history"] = history
        header = ("Analyze this asset and estimate the probability it rises:\n"
                  if directional else
                  "Analyze this opportunity and estimate true probability:\n")
        prompt = header + json.dumps(payload, indent=2, default=str)
        if history:
            prompt += ("\n\n`event_history` is the COMPLETE arc of this event from the "
                       "start of tracking until now: every observation and decision you "
                       "made, every trade you placed, and what happened AFTER each trade "
                       "(realized P&L, resolved outcomes, and any still-open position with "
                       "its unrealized P&L). Reason over this whole history, not just the "
                       "last cycle: what worked, what lost money, where you were over- or "
                       "under-confident, and whether the original thesis is playing out. "
                       "Let these concrete results — especially `lessons_from_this_event` "
                       "and `lifetime_realized_pnl` — shape this estimate and your confidence.")
        if prior:
            prompt += ("\n\nYou have analysed this before (see prior_view), and "
                       "your last decision was '" + str(prior.get("prior_decision")) +
                       "' because: " + str(prior.get("prior_decision_reason")) + ". "
                       "Do NOT start from scratch — build on that. Focus on WHAT CHANGED: "
                       "did sentiment/price move toward or away from your prior estimate, "
                       "and did new information justify the move? If nothing material "
                       "changed, your conclusion should stay consistent with last time.")
        strat = context.get("strategy_lessons")
        if strat:
            prompt += ("\n\nDesk-level strategy track record (what kinds of trades have "
                       "made or lost money — let it calibrate how aggressive vs cautious "
                       "to be here):\n" + strat)
        op = context.get("operator_lessons")
        if op:
            prompt += ("\n\nThe operator has rejected the trades below before. If this "
                       "candidate resembles them, lower your confidence sharply (the human "
                       "will not accept it):\n" + op)
        lessons = context.get("lessons")
        if lessons:
            prompt += "\n\n" + lessons
        return [{"role": "user", "content": prompt}]
