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
