"""LLM-generated plain-English explanations of the agent's decisions.

Runs on the dashboard (display server), not in the trading loop. Given a
thesis, it reads the structured decision trail (research estimate, critic
verdict + disconfirming points, sizing, the gate decision, and any outcome)
and asks an LLM to narrate, in a few sentences, WHY the agent did what it did.

Results are cached in the `explanations` table keyed by thesis and invalidated
when new decision rows arrive for that thesis, so a page refresh never re-spends
tokens.
"""
from __future__ import annotations

import json

from pydantic import BaseModel, Field

from ..agents.llm import BudgetExceeded


class Explanation(BaseModel):
    summary: str = Field(description="1-2 short sentences (max ~45 words) citing "
                         "the decision, deciding reason, and the tweets/prior "
                         "decisions that informed it")


_SYSTEM = (
    "You explain an automated trading agent's decisions to a human operator in "
    "plain English. You are given the structured trail for ONE thesis: what the "
    "research step estimated, how the adversarial critic adjusted it, and what the "
    "gate decided (auto-approved, sent for approval, or rejected). Write ONE or TWO "
    "short sentences (max ~45 words) — no preamble, no markdown. State the decision "
    "and the single deciding reason, citing the final probability and confidence. "
    "Then ground it in the SOURCES: name the specific tweets (paraphrase briefly) "
    "and any prior decision that informed it. Do not list every step. Do not invent "
    "anything not present in the data."
)


def _load_detail(d: dict) -> dict:
    try:
        return json.loads(d.get("detail_json") or "{}")
    except Exception:  # noqa: BLE001
        return {}


def _sources(store, symbol: str, thesis_id: int) -> dict:
    """The actual inputs behind the decision: the tweets used and prior decisions
    on the SAME symbol (which live outside this thesis's own trail)."""
    tweets, tweet_query, priors = [], None, []
    if not symbol:
        return {"tweets": tweets, "tweet_query": tweet_query, "prior_decisions": priors}
    for d in store.decisions_for_symbol(symbol):  # oldest -> newest
        detail = _load_detail(d)
        if d["stage"] == "social" and d["action"] == "enriched":
            tweet_query = detail.get("query", tweet_query)
            if detail.get("sample"):
                tweets = detail["sample"][:3]  # latest enrichment wins
        # prior gate/critique outcomes from EARLIER theses on this symbol
        if (d.get("thesis_id") and d["thesis_id"] != thesis_id
                and d["stage"] in ("gate", "critique", "size")
                and d["action"] in ("approval_requested", "auto_approved", "human_approved",
                                     "reject", "rejected", "limit_rejected")):
            priors.append(f"{d['ts'][:16]}: {d['action']} — {(d.get('reason') or '')[:60]}")
    return {"tweets": tweets, "tweet_query": tweet_query,
            "prior_decisions": priors[-3:]}


def _condense(thesis: dict, decisions: list[dict], outcome: dict | None,
              sources: dict) -> dict:
    """Compact, decision-focused view: the key numbers, the one deciding reason,
    plus the real sources (tweets + prior decisions). Verbose rationale and
    full disconfirming-point lists are intentionally dropped."""
    final_prob = thesis.get("prob_estimate")
    final_conf = thesis.get("confidence")
    deciding = None  # the reason from the last gate/size step (why it ended here)
    for d in reversed(decisions):
        if d["stage"] in ("gate", "size"):
            deciding = f"{d['stage']}/{d['action']}: {d.get('reason')}"
            break
    return {
        "market": thesis.get("market"),
        "final_probability": final_prob,
        "final_confidence": final_conf,
        "critic_verdict": thesis.get("critic_verdict"),
        "decision": deciding,
        "outcome": (None if not outcome else
                    ("YES" if outcome.get("outcome") else "NO")),
        "tweets_used": sources.get("tweets"),
        "tweet_query": sources.get("tweet_query"),
        "prior_decisions_on_this_market": sources.get("prior_decisions"),
    }


def explain_thesis(store, llm, thesis_id: int, force: bool = False) -> dict:
    """Return {thesis_id, summary, model, cached}. Generates + caches on miss.

    Raises BudgetExceeded if the daily LLM budget is spent and nothing cached.
    """
    decisions = store.decisions_for_thesis(thesis_id)
    sig = decisions[-1]["id"] if decisions else 0

    cached = store.get_explanation(thesis_id)
    if cached and not force and cached.get("sig") == sig:
        return {"thesis_id": thesis_id, "summary": cached["text"],
                "model": cached.get("model"), "cached": True}

    thesis = store.get_thesis(thesis_id)
    if not thesis:
        return {"thesis_id": thesis_id, "summary": "No such thesis.",
                "model": None, "cached": False}

    symbol = next((d["symbol"] for d in decisions if d.get("symbol")), "")
    outcome = store.get_thesis_outcome(thesis_id)
    sources = _sources(store, symbol, thesis_id)
    payload = _condense(thesis, decisions, outcome, sources)
    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": "Explain this decision trail:\n"
         + json.dumps(payload, indent=2, default=str)},
    ]
    result = llm.complete("mid", messages, Explanation)
    model = llm.tiers.get("mid", {}).get("model", "mid")
    store.set_explanation(thesis_id, result.summary, model, sig)
    return {"thesis_id": thesis_id, "summary": result.summary,
            "model": model, "cached": False}
