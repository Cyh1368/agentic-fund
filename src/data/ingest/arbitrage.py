"""Cross-venue arbitrage detection for equivalent binary event contracts.

Two venues quote the same yes/no event at different YES prices. Buying YES on
the cheaper venue and NO on the dearer one costs `p_low + (1 - p_high)` and pays
exactly $1 no matter how the event resolves, so the locked gross edge per pair
is `p_high - p_low`. We surface that as an arbitrage Candidate when the gap
clears a configurable threshold (to ignore latency/noise).

Equivalence between markets comes from an explicit mapping (config/fixtures);
when a pair isn't configured, a title token-overlap heuristic can propose one.
Pure functions here; the orchestrator supplies live prices + venue capabilities.
"""
from __future__ import annotations

from ..pipeline import _tokens  # reuse the news/market tokenizer
from ...core.schemas import Candidate, Leg


def compute_arbitrage(pairs: list[dict], quote_fn, *, exec_by_venue: dict[str, bool],
                      min_divergence: float = 0.03) -> list[Candidate]:
    """Build arbitrage candidates from configured equivalent-market `pairs`.

    pairs:    [{"id","event","legs":[{"venue","symbol"}, ...]}]
    quote_fn: (venue, symbol) -> YES price in (0,1), or None if unavailable.
    exec_by_venue: venue -> can we actually place orders there?
    """
    out: list[Candidate] = []
    for pair in pairs:
        quotes = []
        for leg in pair.get("legs", []):
            p = quote_fn(leg["venue"], leg["symbol"])
            if p is not None and 0.0 < p < 1.0:
                quotes.append((leg["venue"], leg["symbol"], float(p)))
        if len(quotes) < 2:
            continue

        low = min(quotes, key=lambda q: q[2])   # buy YES here (underpriced)
        high = max(quotes, key=lambda q: q[2])  # buy NO here (overpriced)
        divergence = high[2] - low[2]
        if divergence < min_divergence:
            continue

        cost_per_pair = low[2] + (1.0 - high[2])  # = 1 - divergence
        legs = [
            Leg(venue=low[0], symbol=low[1], side="yes", price=low[2],
                executable=exec_by_venue.get(low[0], False)),
            Leg(venue=high[0], symbol=high[1], side="no", price=1.0 - high[2],
                executable=exec_by_venue.get(high[0], False)),
        ]
        out.append(Candidate(
            venue=low[0], symbol=pair.get("id", f"{low[1]}/{high[1]}"),
            market=pair.get("event", f"ARB {low[1]} vs {high[1]}"),
            price=cost_per_pair, kind="arbitrage",
            cross_venue_price=high[2], legs=legs,
        ))
    return out


def propose_pairs(markets_by_venue: dict[str, list[dict]], min_overlap: int = 3) -> list[dict]:
    """Heuristically pair equivalent markets ACROSS venues by title token overlap.

    markets_by_venue: venue -> [{"symbol","market"}]. Returns the same shape as
    configured pairs so the result can be fed straight to compute_arbitrage.
    """
    venues = list(markets_by_venue)
    pairs: list[dict] = []
    for i in range(len(venues)):
        for j in range(i + 1, len(venues)):
            va, vb = venues[i], venues[j]
            for ma in markets_by_venue[va]:
                ta = _tokens(ma.get("market", ""))
                best, best_score = None, min_overlap - 1
                for mb in markets_by_venue[vb]:
                    score = len(ta & _tokens(mb.get("market", "")))
                    if score > best_score:
                        best, best_score = mb, score
                if best is not None:
                    pairs.append({
                        "id": f"{ma['symbol']}~{best['symbol']}",
                        "event": ma.get("market", ""),
                        "legs": [{"venue": va, "symbol": ma["symbol"]},
                                 {"venue": vb, "symbol": best["symbol"]}],
                    })
    return pairs
