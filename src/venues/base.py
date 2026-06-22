"""VenueAdapter interface."""
from __future__ import annotations

import math
from abc import ABC, abstractmethod

from ..core.schemas import Intent, OrderResult


class VenueAdapter(ABC):
    name = "base"
    is_live = False  # adapters default to non-live; live requires explicit enable

    @abstractmethod
    def get_balance(self) -> float: ...

    @abstractmethod
    def get_positions(self) -> list[dict]: ...

    @abstractmethod
    def get_quote(self, symbol: str) -> float: ...

    @abstractmethod
    def place_order(self, intent: Intent, idempotency_key: str) -> OrderResult: ...

    @abstractmethod
    def cancel(self, order_id: str) -> bool: ...

    @abstractmethod
    def get_fills(self) -> list[dict]: ...

    def fee_for(self, intent: Intent, price: float) -> float:
        """Default fee model; overridden per venue."""
        return 0.0

    def get_resolutions(self) -> list[dict]:
        """Markets the venue has settled since last asked: [{symbol, outcome}]
        with outcome in {0,1}. Default none; live venues override."""
        return []


def kalshi_fee(contracts: float, price: float) -> float:
    """Kalshi trading fee per side: ceil(0.07 * C * p * (1-p)) in cents -> dollars."""
    return math.ceil(0.07 * contracts * price * (1 - price) * 100) / 100.0
