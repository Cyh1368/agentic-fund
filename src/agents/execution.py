"""ExecutionAgent: turn an approved, sized intent into concrete order params.

Does NOT decide whether to trade — only how to place it. Prefers resting
maker limit orders on Kalshi to cut fees.
"""
from __future__ import annotations

import json

from .base import BaseAgent
from ..core.schemas import ExecutionParams


class ExecutionAgent(BaseAgent):
    name = "execution"
    tier = "cheap"
    output_schema = ExecutionParams
    system_prompt = (
        "You convert an already-approved, already-sized trade intent into "
        "concrete order parameters. You do NOT decide whether to trade. Prefer "
        "post-only maker limit orders (especially on Kalshi event contracts) to "
        "minimize fees. Choose a limit price at or just inside the intent's "
        "limit_price that is likely to rest and fill."
    )

    def build_messages(self, context):
        intent = context["intent"]
        payload = {
            "venue": intent.venue,
            "symbol": intent.symbol,
            "side": intent.side,
            "qty": intent.qty,
            "limit_price": intent.limit_price,
            "kind": intent.kind,
        }
        return [{"role": "user", "content":
                 "Produce order params for this intent:\n" + json.dumps(payload, indent=2)}]

    def fallback(self, intent) -> ExecutionParams:
        """Deterministic params when no LLM is available."""
        return ExecutionParams(
            order_type="limit",
            limit_price=intent.limit_price,
            time_in_force="gtc",
            post_only=(intent.kind == "event_contract"),
            rationale="deterministic fallback (no LLM)",
        )
