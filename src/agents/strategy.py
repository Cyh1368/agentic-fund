"""StrategyAgent: the portfolio-level "what should we look into" agent.

Unlike the research/critic agents (which analyse ONE market in depth), this
agent looks across the whole surfaced universe each cycle and decides which
markets are worth the (costly) deep research pass — steered by the operator's
free-text strategy directive. It proposes; it never sizes or places orders.
"""
from __future__ import annotations

import json

from .base import BaseAgent
from ..core.schemas import StrategyResult


class StrategyAgent(BaseAgent):
    name = "strategy"
    tier = "mid"
    output_schema = StrategyResult
    system_prompt = (
        "You are the strategy lead for an automated trading desk. You do NOT do "
        "deep analysis or place trades; you decide where to point the research "
        "effort this cycle. Given the surfaced market universe, the current "
        "portfolio, the desk's track-record lessons, and — most importantly — the "
        "OPERATOR DIRECTIVE, choose which markets deserve a full research pass now. "
        "Follow the operator directive closely: it expresses the human's current "
        "strategy (themes to favour, things to avoid, risk appetite). Prefer fresh "
        "catalysts and markets that fit the directive; skip ones that clearly don't. "
        "Also learn from your OWN strategy track record (`strategy_lessons`): lean "
        "into the high-level approaches/markets that have actually made money and "
        "pull back from those that have lost — unless the operator directive says "
        "otherwise. Always include any market the operator explicitly asked to look "
        "into. Crucially, RESPECT the operator's past rejections (`operator_lessons`): "
        "if the human has rejected a kind of trade before, do not point research at "
        "similar markets again — those will just be rejected. "
        "Return the symbols to research (best first) and a one-line rationale "
        "that references the directive and/or what has worked."
    )

    def build_messages(self, context):
        universe = context["universe"]  # [{symbol, market, kind, price, catalyst}]
        payload = {
            "operator_directive": context.get("directive") or "(none — use your judgement)",
            "operator_requested_markets": context.get("focus") or [],
            "portfolio": context.get("portfolio"),
            "universe": universe,
        }
        prompt = ("Choose which of these markets to research this cycle:\n"
                  + json.dumps(payload, indent=2, default=str))
        strat = context.get("strategy_lessons")
        if strat:
            prompt += "\n\n" + strat
        op = context.get("operator_lessons")
        if op:
            prompt += "\n\n" + op
        lessons = context.get("lessons")
        if lessons:
            prompt += "\n\n" + lessons
        return [{"role": "user", "content": prompt}]
