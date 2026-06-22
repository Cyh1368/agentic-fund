"""Paper venue: simulates fills against live/last quotes with honest fees.

Default for all venues unless one is explicitly enabled live. Maintains its
own in-memory (and optionally seeded) position/balance state so the
orchestrator can reconcile against an authoritative source.
"""
from __future__ import annotations

import uuid

from .base import VenueAdapter, kalshi_fee
from ..core.schemas import Intent, OrderResult


class PaperVenue(VenueAdapter):
    is_live = False

    def __init__(self, name: str, starting_balance: float = 100.0,
                 quote_source=None, fees: dict | None = None, kind: str = "event_contract"):
        self.name = name
        self._balance = starting_balance
        self._positions: dict[str, dict] = {}
        self._fills: list[dict] = []
        self._orders: dict[str, OrderResult] = {}  # idempotency_key -> result
        self.quote_source = quote_source  # callable(symbol)->price, optional
        self.fees = fees or {}
        self.kind = kind
        self._fixed_quotes: dict[str, float] = {}
        self._pending_resolutions: list[dict] = []

    def set_quote(self, symbol: str, price: float):
        self._fixed_quotes[symbol] = price

    def queue_resolution(self, symbol: str, outcome: int):
        """Mark an event-contract market as settled (1=YES, 0=NO). Surfaced via
        get_resolutions() on the next cycle so the agent can learn from it."""
        self._pending_resolutions.append({"symbol": symbol, "outcome": int(outcome)})

    def get_resolutions(self) -> list[dict]:
        out, self._pending_resolutions = self._pending_resolutions, []
        return out

    def settle(self, symbol: str, outcome: int) -> dict | None:
        """Settle an open event-contract position: YES pays $1/contract, NO $0.
        Credits the cash balance, closes the position, returns realized P&L."""
        pos = self._positions.get(symbol)
        if not pos or pos["qty"] == 0:
            return None
        qty, avg = pos["qty"], pos["avg_price"]
        payout = qty * (1.0 if int(outcome) else 0.0)
        realized = payout - qty * avg          # cost was already paid at entry
        self._balance += payout
        pos["qty"] = 0.0
        return {"symbol": symbol, "qty": qty, "avg_price": avg,
                "outcome": int(outcome), "realized_pnl": realized}

    def get_balance(self) -> float:
        return self._balance

    def get_positions(self) -> list[dict]:
        return [dict(symbol=s, **p) for s, p in self._positions.items() if p["qty"] != 0]

    def get_quote(self, symbol: str) -> float:
        if symbol in self._fixed_quotes:
            return self._fixed_quotes[symbol]
        if self.quote_source:
            return self.quote_source(symbol)
        raise KeyError(f"no quote for {symbol}")

    def fee_for(self, intent: Intent, price: float) -> float:
        if intent.kind == "event_contract":
            return kalshi_fee(intent.qty, price)
        taker = self.fees.get("crypto_taker", 0.0025)
        return price * intent.qty * taker

    def place_order(self, intent: Intent, idempotency_key: str) -> OrderResult:
        # Idempotency: never resend; return prior result.
        if idempotency_key in self._orders:
            return self._orders[idempotency_key]

        try:
            mkt = self.get_quote(intent.symbol)
        except KeyError:
            mkt = intent.limit_price

        # simple fill model: limit fills at min(limit, market) for buys
        fill_price = min(intent.limit_price, mkt) if intent.side in ("buy", "yes") else max(intent.limit_price, mkt)
        fee = self.fee_for(intent, fill_price)
        cost = fill_price * intent.qty + fee

        if intent.side in ("buy", "yes") and cost > self._balance:
            res = OrderResult(
                venue=self.name, symbol=intent.symbol, side=intent.side,
                qty=intent.qty, price=fill_price, fee=fee, status="rejected",
                order_id="", idempotency_key=idempotency_key,
                reason="insufficient paper balance",
            )
            self._orders[idempotency_key] = res
            return res

        oid = uuid.uuid4().hex[:12]
        # update internal paper state
        pos = self._positions.setdefault(
            intent.symbol, {"qty": 0.0, "avg_price": 0.0, "side": intent.side, "venue": self.name})
        if intent.side in ("buy", "yes"):
            new_qty = pos["qty"] + intent.qty
            pos["avg_price"] = ((pos["qty"] * pos["avg_price"] + intent.qty * fill_price) / new_qty) if new_qty else fill_price
            pos["qty"] = new_qty
            self._balance -= cost
        else:
            pos["qty"] -= intent.qty
            self._balance += fill_price * intent.qty - fee

        res = OrderResult(
            venue=self.name, symbol=intent.symbol, side=intent.side,
            qty=intent.qty, price=fill_price, fee=fee, status="filled",
            order_id=oid, idempotency_key=idempotency_key,
        )
        self._orders[idempotency_key] = res
        self._fills.append(res.model_dump())
        return res

    def cancel(self, order_id: str) -> bool:
        return True  # nothing rests in this simple model

    def get_fills(self) -> list[dict]:
        return list(self._fills)
