"""Decision/outcome journal + calibration (Brier score)."""
from __future__ import annotations


def brier_score(predictions: list[tuple[float, int]]) -> float:
    """Mean squared error of predicted prob vs realized 0/1."""
    if not predictions:
        return float("nan")
    return sum((p - o) ** 2 for p, o in predictions) / len(predictions)


def calibration_report(store) -> dict:
    rows = store.theses_with_outcomes()
    preds = [(r["prob_estimate"], int(r["outcome"])) for r in rows]
    bs = brier_score(preds)
    # confidence vs accuracy buckets
    buckets: dict[str, dict] = {}
    for r in rows:
        conf = r["confidence"]
        b = "low" if conf < 0.6 else ("mid" if conf < 0.8 else "high")
        d = buckets.setdefault(b, {"n": 0, "correct": 0})
        d["n"] += 1
        pred_yes = r["prob_estimate"] >= 0.5
        if pred_yes == bool(r["outcome"]):
            d["correct"] += 1
    return {
        "n": len(preds),
        "brier_score": bs,
        "confidence_buckets": buckets,
    }
