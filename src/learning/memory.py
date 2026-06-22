"""Performance memory: turn the agent's own resolved history into feedback.

Everything here is derived from the persisted DB (theses, outcomes, trades,
decision_log), so the agent's "experience" survives restarts and compounds as
it trades. The feedback it produces is deliberately *risk-reducing only*:

  - `confidence_multiplier` in [0.5, 1.0] — shrinks new confidence when the
    agent has been overconfident or losing money.
  - `edge_haircut` in [0.3, 1.0] — pulls the probability estimate back toward
    the market price when realized edge has fallen short of predicted edge.

Both default to 1.0 (no effect) until there are enough resolved samples, so a
cold-started agent is never distorted by noise.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, asdict

from ..journal.journal import brier_score
from .categorize import categorize, reason_theme

# Don't let the agent "learn" from a handful of lucky/unlucky resolutions.
MIN_SAMPLES = 5
CONF_FLOOR = 0.5
EDGE_FLOOR = 0.3


@dataclass
class PerformanceMemory:
    n_resolved: int = 0
    brier: float | None = None
    hit_rate: float | None = None          # directional accuracy on resolved theses
    mean_confidence: float | None = None
    calibration_gap: float = 0.0           # mean_confidence - hit_rate (>0 = overconfident)
    n_pnl: int = 0
    total_pnl: float = 0.0
    win_rate: float | None = None
    edge_realization: float | None = None  # realized / predicted edge
    winners: list[dict] = field(default_factory=list)
    losers: list[dict] = field(default_factory=list)
    conf_multiplier: float = 1.0
    edge_haircut: float = 1.0
    patterns: list[str] = field(default_factory=list)  # by-category meta-lessons

    def to_dict(self) -> dict:
        return asdict(self)


def build_memory(store, min_samples: int = MIN_SAMPLES) -> PerformanceMemory:
    m = PerformanceMemory()

    # ---- calibration from resolved (binary-outcome) theses ----
    resolved = store.theses_with_outcomes()
    m.n_resolved = len(resolved)
    if resolved:
        preds = [(r["prob_estimate"], int(r["outcome"])) for r in resolved]
        m.brier = brier_score(preds)
        hits = sum(1 for p, o in preds if (p >= 0.5) == bool(o))
        m.hit_rate = hits / len(preds)
        m.mean_confidence = sum(r["confidence"] for r in resolved) / len(resolved)
        m.calibration_gap = m.mean_confidence - m.hit_rate

    # ---- realized P&L per thesis ----
    pnl_rows = store.thesis_pnl()
    m.n_pnl = len(pnl_rows)
    if pnl_rows:
        m.total_pnl = sum(r["pnl"] for r in pnl_rows)
        wins = sum(1 for r in pnl_rows if r["pnl"] > 0)
        m.win_rate = wins / len(pnl_rows)
        ranked = sorted(pnl_rows, key=lambda r: r["pnl"], reverse=True)
        m.winners = [{"market": r["market"], "pnl": round(r["pnl"], 3)} for r in ranked[:3] if r["pnl"] > 0]
        m.losers = [{"market": r["market"], "pnl": round(r["pnl"], 3)} for r in ranked[-3:] if r["pnl"] < 0]

        # ---- edge realization: did we make what we expected to? ----
        predicted = store.predicted_edges()
        pred_sum = sum(predicted.get(r["id"], 0.0) for r in pnl_rows if predicted.get(r["id"], 0.0) > 0)
        real_sum = sum(r["pnl"] for r in pnl_rows if predicted.get(r["id"], 0.0) > 0)
        if pred_sum > 0:
            m.edge_realization = real_sum / pred_sum

    m.conf_multiplier = _confidence_multiplier(m, min_samples)
    m.edge_haircut = _edge_haircut(m, min_samples)
    m.patterns = category_patterns(store)
    return m


def category_patterns(store, min_n: int = 4) -> list[str]:
    """Mine *kinds* of markets the agent systematically misjudges or over-rejects.

    Two angles, both per market-category:
      - behaviour: a category it rejects almost every time (possible over-skepticism)
      - accuracy:  a category where resolved calls are poorly calibrated / lose money
    Surfaced as short prompt lessons so the agent self-corrects on the NEXT market
    of that kind, before any single market resolves.
    """
    patterns: list[str] = []

    # ---- behaviour: systematic rejection by category (from tracked memory) ----
    try:
        tracked = store.tracked_events()
    except Exception:  # noqa: BLE001
        tracked = []
    behav: dict[str, dict] = {}
    for t in tracked:
        cat = categorize(t.get("market", ""))
        d = behav.setdefault(cat, {"n": 0, "rejected": 0, "themes": Counter()})
        d["n"] += 1
        if t.get("last_decision") == "rejected":
            d["rejected"] += 1
            d["themes"][reason_theme(t.get("last_reason", ""))] += 1
    for cat, d in behav.items():
        if cat == "other" or d["n"] < min_n:
            continue
        rate = d["rejected"] / d["n"]
        if rate >= 0.8 and d["themes"]:
            theme = d["themes"].most_common(1)[0][0]
            patterns.append(
                f"You have rejected {d['rejected']}/{d['n']} '{cat}' markets, usually for "
                f"'{theme}'. Either there is genuinely no edge in {cat} markets, or you are "
                f"systematically over-skeptical here — demand a concrete reason before "
                f"dismissing the next one.")

    # ---- accuracy: calibration / P&L by category (needs resolved outcomes) ----
    try:
        resolved = store.theses_with_outcomes()
    except Exception:  # noqa: BLE001
        resolved = []
    acc: dict[str, list] = {}
    for r in resolved:
        acc.setdefault(categorize(r.get("market", "")), []).append(r)
    for cat, rows in acc.items():
        if cat == "other" or len(rows) < min_n:
            continue
        preds = [(x["prob_estimate"], int(x["outcome"])) for x in rows]
        bs = brier_score(preds)
        hit = sum(1 for p, o in preds if (p >= 0.5) == bool(o)) / len(preds)
        if bs is not None and (bs > 0.25 or hit < 0.5):
            patterns.append(
                f"Your '{cat}' calls are poorly calibrated ({len(rows)} resolved, "
                f"Brier {bs:.2f}, hit-rate {hit:.0%}). Be extra skeptical and lower "
                f"confidence on {cat} markets.")
    return patterns


def _confidence_multiplier(m: PerformanceMemory, min_samples: int) -> float:
    mult = 1.0
    # Overconfidence: stated confidence ran ahead of realized accuracy.
    if m.n_resolved >= min_samples and m.calibration_gap > 0:
        mult *= max(CONF_FLOOR, 1.0 - m.calibration_gap)
    # Losing money / sub-coinflip win rate -> be more cautious.
    if m.n_pnl >= min_samples and m.win_rate is not None and m.win_rate < 0.5:
        mult *= max(CONF_FLOOR, 0.5 + m.win_rate)  # win_rate 0 -> 0.5x, 0.5 -> 1.0x
    return round(max(CONF_FLOOR, min(1.0, mult)), 4)


def _edge_haircut(m: PerformanceMemory, min_samples: int) -> float:
    if m.n_pnl >= min_samples and m.edge_realization is not None and m.edge_realization < 1.0:
        return round(max(EDGE_FLOOR, min(1.0, m.edge_realization)), 4)
    return 1.0


def apply_edge_haircut(prob: float, price: float, haircut: float) -> float:
    """Pull the probability estimate toward the market price by `haircut`.

    haircut=1.0 leaves it unchanged; <1.0 shrinks the implied edge, which can
    only reduce position size (or zero it) downstream.
    """
    return price + (prob - price) * haircut


def lessons_text(m: PerformanceMemory) -> str:
    """Compact, in-context experience summary injected into agent prompts."""
    if m.n_resolved == 0 and m.n_pnl == 0:
        return ""
    parts = ["Your own track record so far (learn from it; be more skeptical where it shows you were wrong):"]
    if m.brier is not None:
        parts.append(f"- resolved theses: {m.n_resolved}, Brier={m.brier:.3f}, "
                     f"directional hit-rate={m.hit_rate:.0%}, mean stated confidence={m.mean_confidence:.0%}.")
        if m.calibration_gap > 0.05:
            parts.append(f"- You have been OVERCONFIDENT by ~{m.calibration_gap:.0%}; lower your confidence accordingly.")
    if m.win_rate is not None:
        parts.append(f"- closed trades: {m.n_pnl}, win-rate={m.win_rate:.0%}, total realized P&L=${m.total_pnl:.2f}.")
    if m.edge_realization is not None and m.edge_realization < 0.8:
        parts.append(f"- Realized edge has been only ~{m.edge_realization:.0%} of predicted; your edge estimates are too rosy.")
    if m.winners:
        parts.append("- recent winners: " + "; ".join(f"{w['market']} (+{w['pnl']})" for w in m.winners))
    if m.losers:
        parts.append("- recent losers: " + "; ".join(f"{l['market']} ({l['pnl']})" for l in m.losers))
    return "\n".join(parts)
