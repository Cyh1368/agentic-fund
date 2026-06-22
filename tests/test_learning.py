"""Tests for the learning/performance-memory feedback loop."""
from __future__ import annotations

from src.learning import memory as learning


class FakeStore:
    """Minimal store stub exposing only what build_memory reads."""
    def __init__(self, resolved, pnl, edges):
        self._resolved, self._pnl, self._edges = resolved, pnl, edges

    def theses_with_outcomes(self):
        return self._resolved

    def thesis_pnl(self):
        return self._pnl

    def predicted_edges(self):
        return self._edges


def test_no_history_is_neutral():
    m = learning.build_memory(FakeStore([], [], {}))
    assert m.conf_multiplier == 1.0
    assert m.edge_haircut == 1.0
    assert learning.lessons_text(m) == ""


def test_below_min_samples_does_not_distort():
    # 3 awful resolutions, but under MIN_SAMPLES -> no effect yet.
    resolved = [{"prob_estimate": 0.9, "confidence": 0.9, "outcome": 0}] * 3
    m = learning.build_memory(FakeStore(resolved, [], {}))
    assert m.conf_multiplier == 1.0


def test_overconfidence_shrinks_confidence():
    # 6 high-confidence calls that were all wrong -> big calibration gap.
    resolved = [{"prob_estimate": 0.9, "confidence": 0.9, "outcome": 0}] * 6
    m = learning.build_memory(FakeStore(resolved, [], {}))
    assert m.calibration_gap > 0
    assert m.conf_multiplier < 1.0
    assert m.conf_multiplier >= learning.CONF_FLOOR


def test_losing_money_shrinks_confidence():
    pnl = [{"id": i, "market": f"M{i}", "confidence": 0.7,
            "critic_verdict": "support", "pnl": -1.0, "n_trades": 1} for i in range(6)]
    m = learning.build_memory(FakeStore([], pnl, {}))
    assert m.win_rate == 0.0
    assert m.conf_multiplier < 1.0


def test_edge_haircut_when_realized_below_predicted():
    # predicted edge 2.0 each, realized only 0.5 each -> ~25% realization.
    pnl = [{"id": i, "market": f"M{i}", "confidence": 0.7,
            "critic_verdict": "support", "pnl": 0.5, "n_trades": 1} for i in range(6)]
    edges = {i: 2.0 for i in range(6)}
    m = learning.build_memory(FakeStore([], pnl, edges))
    assert m.edge_realization < 0.5
    assert learning.EDGE_FLOOR <= m.edge_haircut < 1.0


def test_apply_edge_haircut_pulls_toward_price():
    # prob 0.70, price 0.50, haircut 0.5 -> 0.50 + (0.20*0.5) = 0.60
    assert abs(learning.apply_edge_haircut(0.70, 0.50, 0.5) - 0.60) < 1e-9
    # haircut 1.0 leaves it unchanged
    assert learning.apply_edge_haircut(0.70, 0.50, 1.0) == 0.70


def test_good_track_record_stays_neutral():
    # well-calibrated + profitable -> no penalty.
    resolved = [{"prob_estimate": 0.8, "confidence": 0.7, "outcome": 1}] * 6
    pnl = [{"id": i, "market": f"M{i}", "confidence": 0.7,
            "critic_verdict": "support", "pnl": 1.0, "n_trades": 1} for i in range(6)]
    edges = {i: 0.8 for i in range(6)}
    m = learning.build_memory(FakeStore(resolved, pnl, edges))
    assert m.conf_multiplier == 1.0
    assert m.edge_haircut == 1.0
    assert "track record" in learning.lessons_text(m)


# ---------- full event-history lifecycle (not just last cycle) ----------
def test_event_history_tracks_full_lifecycle(tmp_path):
    import importlib
    from src.data.store import Store
    from src.core.schemas import OrderResult
    from src.learning.memory import event_history

    s = Store(str(tmp_path / "h.db")); s.init_db()
    tid = s.add_thesis("Bitcoin (BTC/USD)", "research+critic", 0.62, 0.7, "support")
    s.log_decision("research", "estimated", symbol="BTC/USD", thesis_id=tid,
                   reason="prob=0.62", detail={"prob_estimate": 0.62, "confidence": 0.7},
                   cycle="c1")
    s.log_decision("size", "sized", symbol="BTC/USD", thesis_id=tid,
                   detail={"qty": 0.001, "edge": 0.2, "price": 60000}, cycle="c1")
    s.record_trade(OrderResult(venue="alpaca", symbol="BTC/USD", side="buy", qty=0.001,
                   price=60000, fee=0.1, status="filled", order_id="x",
                   idempotency_key="k1"), tid)
    s.record_trade(OrderResult(venue="alpaca", symbol="BTC/USD", side="sell", qty=0.001,
                   price=59000, fee=0.1, status="filled", order_id="y",
                   idempotency_key="k2"), tid, realized_pnl=-1.3)
    s.log_decision("research", "estimated", symbol="BTC/USD", thesis_id=tid,
                   reason="re-evaluate", cycle="c2")

    h = event_history(s, "alpaca", "BTC/USD")
    # spans multiple cycles, captures every trade and the realized loss
    assert h["observations"] == 3
    assert len(h["trades"]) == 2
    assert h["closed_trades"] == 1 and h["losses"] == 1
    assert h["lifetime_realized_pnl"] == -1.3
    assert any("lost $1.30" in l for l in h["lessons_from_this_event"])

    # a symbol never seen has no fabricated history
    assert event_history(s, "alpaca", "NEVER/SEEN") is None


# ---------- strategy-level self-learning ----------
def test_strategy_lessons_learn_what_works(tmp_path):
    from src.data.store import Store
    from src.core.schemas import OrderResult
    from src.learning.memory import strategy_lessons_text, strategy_performance

    s = Store(str(tmp_path / "s.db")); s.init_db()
    tb = s.add_thesis("Bitcoin (BTC/USD)", "research+critic", 0.6, 0.7, "support")
    ts = s.add_thesis("Solana (SOL/USD)", "research+critic", 0.6, 0.7, "support")

    def trade(sym, pnl, idem, tid):
        s.record_trade(OrderResult(venue="alpaca", symbol=sym, side="sell", qty=1, price=1,
                       fee=0, status="filled", order_id="o", idempotency_key=idem),
                       tid, realized_pnl=pnl)
    for i, p in enumerate([1.0, 0.5, 0.8]): trade("BTC/USD", p, f"b{i}", tb)
    for i, p in enumerate([-0.7, -0.4, -0.9]): trade("SOL/USD", p, f"s{i}", ts)

    perf = strategy_performance(s)
    syms = {b["key"]: b for b in perf["symbols"]}
    assert syms["BTC/USD"]["pnl"] == 2.3 and syms["BTC/USD"]["win_rate"] == 1.0
    assert syms["SOL/USD"]["pnl"] == -2.0 and syms["SOL/USD"]["win_rate"] == 0.0

    text = strategy_lessons_text(s)
    assert "WORKS — BTC/USD" in text and "LOSES — SOL/USD" in text
    # below-threshold history yields no (noisy) lessons
    assert strategy_lessons_text(s, min_n=10) == ""
