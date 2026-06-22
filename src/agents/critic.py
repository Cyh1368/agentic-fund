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
        "market price already reflects the cited evidence."
    )

    def build_messages(self, context):
        cand = context["candidate"]
        research = context["research"]
        payload = {
            "market": cand.market,
            "market_price": cand.price,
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
