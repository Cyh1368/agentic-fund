"""CriticAgent: adversarial red-team of a research thesis."""
from __future__ import annotations

import json

from .base import BaseAgent
from ..core.schemas import CriticResult


class CriticAgent(BaseAgent):
    name = "critic"
    tier = "strong"  # red-team gets the strong tier
    output_schema = CriticResult
    system_prompt = (
        "You are an adversarial trading critic. Your job is to attack a thesis: "
        "find disconfirming evidence, overconfidence, and edges that are already "
        "priced in or based on stale news. Decide a verdict: 'support' if the "
        "thesis survives scrutiny, 'weaken' if it needs a lower probability, "
        "'reject' if the edge is illusory or already priced. If you would adjust "
        "the probability, give adjusted_prob. Set is_already_priced=true when the "
        "market price already reflects the cited evidence.\n"
        "For DIRECTIONAL crypto/stock theses (prob_estimate = P(price rises over "
        "a few hours), 0.5 = no edge): be especially harsh on sentiment-only "
        "calls. Twitter sentiment is noisy, often manipulated (shills, bots, "
        "coordinated pumps) and frequently lagging the move. Reject or weaken "
        "toward 0.5 when the call rests on hype, thin/mixed chatter, or sentiment "
        "that already moved the price. Only support a confident directional view "
        "when the signal is fresh, one-sided, credible, and not yet reflected."
    )

    def build_messages(self, context):
        cand = context["candidate"]
        research = context["research"]
        directional = getattr(cand, "kind", "event_contract") in ("crypto", "stock")
        payload = {
            "market": cand.market,
            "kind": getattr(cand, "kind", "event_contract"),
            "thesis_type": "directional_price" if directional else "event_resolution",
            ("spot_price" if directional else "market_price"): cand.price,
            "recent_tweets": cand.social,
            "research_prob_estimate": research.prob_estimate,
            "research_confidence": research.confidence,
            "research_rationale": research.rationale,
            "key_evidence": research.key_evidence,
        }
        prompt = "Red-team this thesis:\n" + json.dumps(payload, indent=2)
        lessons = context.get("lessons")
        if lessons:
            prompt += "\n\n" + lessons
        return [{"role": "user", "content": prompt}]
