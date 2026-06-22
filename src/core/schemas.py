"""Pydantic models for all agent I/O and structured intents."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Leg(BaseModel):
    """One side of a multi-venue (e.g. arbitrage) position."""
    venue: str
    symbol: str
    side: Literal["yes", "no", "buy", "sell"] = "yes"
    price: float                # cost to enter this leg per unit (0..1 for contracts)
    executable: bool = True     # False for read-only/unfunded venues (manual leg)


class Candidate(BaseModel):
    """A surfaced opportunity from the scan phase."""
    venue: str
    symbol: str
    market: str                 # human-readable market/question
    price: float                # current market price (prob for event contracts);
                                # for arbitrage, the cost-per-pair to lock the position
    kind: Literal["event_contract", "crypto", "stock", "arbitrage"] = "event_contract"
    catalyst: Optional[str] = None
    cross_venue_price: Optional[float] = None  # for arbitrage comparison
    news: list[str] = Field(default_factory=list)
    social: list[str] = Field(default_factory=list)  # recent tweets (twitterapi.io)
    # Arbitrage: the complementary legs across venues (buy YES cheap + NO dear).
    legs: list[Leg] = Field(default_factory=list)
    # Deterministic test override: when set, the orchestrator skips the LLM
    # research/critic agents and uses these values directly.
    force_prob: Optional[float] = None
    force_confidence: Optional[float] = None


class Tweet(BaseModel):
    """Normalized tweet from the twitterapi.io feed."""
    id: str
    text: str
    url: Optional[str] = None
    created_at: Optional[str] = None
    author: Optional[str] = None        # handle / userName
    author_name: Optional[str] = None
    retweet_count: int = 0
    reply_count: int = 0
    like_count: int = 0
    view_count: int = 0
    lang: Optional[str] = None


class ResearchResult(BaseModel):
    prob_estimate: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    key_evidence: list[str] = Field(default_factory=list)


class CriticResult(BaseModel):
    verdict: Literal["support", "weaken", "reject"]
    disconfirming_points: list[str] = Field(default_factory=list)
    adjusted_prob: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    is_already_priced: bool = False


class Intent(BaseModel):
    """A sized, gated trade intent."""
    venue: str
    symbol: str
    side: Literal["buy", "sell", "yes", "no"]
    qty: float
    limit_price: float
    kind: str = "event_contract"
    prob_estimate: float = 0.5
    confidence: float = 0.5
    edge: float = 0.0
    est_cost: float = 0.0
    notional: float = 0.0
    thesis_id: Optional[int] = None
    idempotency_key: Optional[str] = None


class OrderResult(BaseModel):
    venue: str
    symbol: str
    side: str
    qty: float
    price: float
    fee: float
    status: Literal["filled", "rejected", "pending"]
    order_id: str
    idempotency_key: str
    reason: Optional[str] = None


class StrategyResult(BaseModel):
    """Output of the StrategyAgent: which surfaced markets to research now."""
    research: list[str] = Field(default_factory=list,
                                description="symbols to research this cycle, best first")
    rationale: str = ""


class ExecutionParams(BaseModel):
    """Output of the ExecutionAgent: concrete order params."""
    order_type: Literal["limit", "market"] = "limit"
    limit_price: float
    time_in_force: Literal["gtc", "ioc", "day"] = "gtc"
    post_only: bool = True  # prefer maker on Kalshi to cut fees
    rationale: str = ""
