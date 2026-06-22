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

import json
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


def event_history(store, venue: str, symbol: str, timeline_cap: int = 20) -> dict | None:
    """Full lifecycle of ONE event/asset, from the start of tracking until now.

    Unlike a single prior-cycle snapshot, this assembles EVERYTHING the agent did
    on this symbol and everything that happened afterwards, so a new decision is
    made with the complete arc in view:

      - every observation/decision in the trail (condensed; the tail is shown in
        full, while older history is summarised so the prompt stays bounded),
      - every executed trade (entries and settlements) with realized P&L,
      - the outcome of resolved theses, the current open position and its
        unrealized P&L, and lifetime realized P&L on this symbol,
      - plain lessons mined from this symbol's own wins and losses.

    Returns None when the symbol has no recorded history yet (a brand-new event).
    """
    decisions = store.decisions_for_symbol(symbol)
    if not decisions:
        return None
    trades = store.trades_for_symbol(symbol)

    # ---- per-symbol realized/closed P&L and outcomes ----
    realized = sum(t.get("realized_pnl", 0.0) or 0.0 for t in trades)
    closed = [t for t in trades if (t.get("realized_pnl") or 0.0) != 0.0]
    wins = sum(1 for t in closed if t["realized_pnl"] > 0)
    losses = sum(1 for t in closed if t["realized_pnl"] < 0)

    # outcomes for any theses that traded this symbol
    outcomes = {}
    for t in trades:
        tid = t.get("thesis_id")
        if tid is not None and tid not in outcomes:
            o = store.get_thesis_outcome(tid)
            if o:
                outcomes[tid] = "YES" if o.get("outcome") else "NO"

    # current open position on this venue+symbol
    open_pos = None
    for p in store.open_positions():
        if p["venue"] == venue and p["symbol"] == symbol and p.get("qty"):
            open_pos = {"qty": round(p["qty"], 6), "avg_price": p["avg_price"],
                        "unrealized_pnl": round(p.get("unrealized_pnl", 0.0), 4)}
            break

    # ---- condensed timeline (older history summarised, recent shown fully) ----
    def _row(d):
        try:
            detail = json.loads(d.get("detail_json") or "{}")
        except Exception:  # noqa: BLE001
            detail = {}
        keep = {k: detail[k] for k in (
            "prob_estimate", "confidence", "final_prob", "final_conf",
            "verdict", "is_already_priced", "qty", "edge", "price") if k in detail}
        return {"ts": d["ts"], "stage": d["stage"], "action": d["action"],
                "reason": (d.get("reason") or "")[:140], **keep}

    n_total = len(decisions)
    tail = decisions[-timeline_cap:]
    timeline = [_row(d) for d in tail]
    older = n_total - len(tail)

    # ---- lessons mined from THIS symbol's realized outcomes ----
    lessons: list[str] = []
    for t in closed:
        verb = "earned" if t["realized_pnl"] > 0 else "lost"
        lessons.append(
            f"A {t['side']} of {t['qty']} @ {t['price']} on {t['executed_at']} "
            f"{verb} ${abs(t['realized_pnl']):.2f}"
            + (f" (resolved {outcomes.get(t['thesis_id'])})" if outcomes.get(t.get('thesis_id')) else ""))
    if open_pos:
        lessons.append(
            f"You currently HOLD {open_pos['qty']} @ {open_pos['avg_price']} "
            f"(unrealized ${open_pos['unrealized_pnl']:.2f}) — this trade is not yet resolved; "
            f"judge whether the original thesis still holds before adding or reversing.")

    return {
        "symbol": symbol, "venue": venue,
        "first_tracked": decisions[0]["ts"], "observations": n_total,
        "lifetime_realized_pnl": round(realized, 4),
        "closed_trades": len(closed), "wins": wins, "losses": losses,
        "open_position": open_pos,
        "outcomes": outcomes,
        "older_history_summarised": older,
        "timeline": timeline,
        "trades": [{"ts": t["executed_at"], "side": t["side"], "qty": t["qty"],
                    "price": t["price"], "realized_pnl": round(t.get("realized_pnl", 0.0) or 0.0, 4)}
                   for t in trades],
        "lessons_from_this_event": lessons,
    }


def strategy_performance(store, min_n: int = 3) -> dict:
    """Aggregate realized results by symbol AND by market category, so the
    strategy layer can learn which HIGH-LEVEL approaches pay off and which lose.

    Returns {"symbols": [...], "categories": [...]} where each entry is
    {key, n, wins, losses, win_rate, pnl}. Only buckets with >= min_n closed
    trades are kept (avoid learning from noise)."""
    def _bucket(rows, key_fn):
        agg: dict[str, dict] = {}
        for r in rows:
            k = key_fn(r)
            d = agg.setdefault(k, {"key": k, "n": 0, "wins": 0, "losses": 0, "pnl": 0.0})
            d["n"] += int(r.get("n", 1))
            d["wins"] += int(r.get("wins", 0))
            d["losses"] += int(r.get("losses", 0))
            d["pnl"] += float(r.get("pnl", 0.0))
        out = []
        for d in agg.values():
            if d["n"] < min_n:
                continue
            d["win_rate"] = round(d["wins"] / d["n"], 3) if d["n"] else None
            d["pnl"] = round(d["pnl"], 4)
            out.append(d)
        return sorted(out, key=lambda x: x["pnl"], reverse=True)

    sym = store.symbol_pnl()
    # categories: reuse per-thesis realized P&L, classified by market text.
    cat_rows = []
    for r in store.thesis_pnl():
        # count per THESIS (one resolved thesis = one sample) so win-rate is
        # consistent with the wins/losses tallied below.
        cat_rows.append({"cat": categorize(r.get("market", "")), "n": 1,
                         "wins": 1 if r["pnl"] > 0 else 0, "losses": 1 if r["pnl"] < 0 else 0,
                         "pnl": r["pnl"]})
    return {"symbols": _bucket(sym, lambda r: r["symbol"]),
            "categories": _bucket(cat_rows, lambda r: r["cat"])}


def strategy_lessons_text(store, min_n: int = 3) -> str:
    """Compact 'what works / what doesn't' summary for the strategy + research
    agents, derived from realized P&L by symbol and category."""
    perf = strategy_performance(store, min_n)
    buckets = perf["symbols"] + [c for c in perf["categories"]
                                 if c["key"] != "other"]
    if not buckets:
        return ""
    parts = ["Strategy track record — what has and hasn't worked (use this to target "
             "research where you have an edge, and avoid approaches that have lost):"]
    for b in buckets:
        wr = "n/a" if b["win_rate"] is None else f"{b['win_rate']:.0%}"
        if b["pnl"] > 0:
            parts.append(f"- WORKS — {b['key']}: {b['n']} closed, win-rate {wr}, "
                         f"realized +${b['pnl']:.2f}. Keep prioritising this.")
        elif b["pnl"] < 0:
            parts.append(f"- LOSES — {b['key']}: {b['n']} closed, win-rate {wr}, "
                         f"realized ${b['pnl']:.2f}. Deprioritise or demand a much stronger signal.")
        else:
            parts.append(f"- NEUTRAL — {b['key']}: {b['n']} closed, win-rate {wr}, flat P&L.")
    return "\n".join(parts)


def operator_rejection_lessons(store, limit: int = 20) -> str:
    """What the OPERATOR won't accept, learned from rejected approvals.

    Each time the human rejects a proposed trade we capture its key attributes
    (and any reason they gave). This summary is fed to the strategy and research
    agents so they stop proposing the same kind of trade."""
    try:
        rejected = store.rejected_approvals(limit)
    except Exception:  # noqa: BLE001
        return ""
    if not rejected:
        return ""

    lines, prices = [], []
    for r in rejected:
        try:
            i = json.loads(r.get("intent_json") or "{}")
        except Exception:  # noqa: BLE001
            continue
        price = i.get("limit_price")
        if isinstance(price, (int, float)):
            prices.append(price)
        title = i.get("symbol", "?")
        try:
            t = store.get_tracked(i.get("venue", ""), i.get("symbol", ""))
            if t and t.get("market"):
                title = t["market"]
        except Exception:  # noqa: BLE001
            pass
        desc = (f"{i.get('side','?')} {title[:60]} "
                f"(price {price}, notional ${i.get('notional',0):.2f}, "
                f"conf {i.get('confidence',0):.2f}, edge {i.get('edge',0):.1f})")
        if r.get("decided_reason"):
            desc += f" — you said: {r['decided_reason'][:80]}"
        lines.append("- " + desc)

    parts = [f"Trades YOU (the operator) have REJECTED ({len(lines)}). Do NOT propose "
             "similar trades again; treat these as hard preferences:"]
    parts.extend(lines[:8])
    # cheap pattern hint: rejections clustered on extreme-longshot contracts
    longshots = sum(1 for p in prices if p is not None and (p < 0.02 or p > 0.98))
    if longshots >= 2:
        parts.append("- PATTERN: you reject longshot event contracts priced near 0 or 1. "
                     "Avoid proposing near-zero/near-one priced contracts unless evidence is exceptional.")
    return "\n".join(parts)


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
