"""Batch scoring: features at a date, calibrated probabilities, bands and reasons."""

from __future__ import annotations

import numpy as np
import pandas as pd

from churnsvc.artifact import LogisticArtifact
from churnsvc.features import FEATURE_LABELS, check_features

# Reasons are chosen by groups of related inputs, not single coefficients. The
# inputs are strongly correlated, so a single coefficient can carry a sign that
# only makes sense holding the others fixed (net spend in the last 90 days has a
# positive one). A group is a reason only if its summed contribution adds at least
# MIN_REASON to the log-odds; it is then described by its input that pushes risk
# up the most *in the direction that raises churn on its own* (RISKY_DIRECTION,
# from the univariate analysis in notebook 1). Tiny or counter-intuitive effects
# are never shown: they flip between monthly refits and read as noise to a CRM user.
MIN_REASON = 0.1
REASON_GROUPS = {
    "frequency": ["orders_90", "orders_365", "active_months_365"],
    "spend": ["spend_90", "spend_365", "spend_prev_90", "avg_order_value_365"],
    "recency": ["recency_days"],
    "gaps": ["avg_gap_days", "last_gap_days", "single_purchase"],
    "tenure": ["tenure_days"],
    "range": ["products_365", "cancel_share_365"],
}
RISKY_DIRECTION = {  # +1: higher means more churn on its own, -1: lower means more churn
    "orders_90": -1, "orders_365": -1, "active_months_365": -1,
    "spend_90": -1, "spend_365": -1, "spend_prev_90": -1, "avg_order_value_365": -1,
    "recency_days": 1, "avg_gap_days": 1, "last_gap_days": 1, "single_purchase": 1,
    "tenure_days": -1, "products_365": -1, "cancel_share_365": -1,
}  # fmt: skip
LABELS = {**FEATURE_LABELS, "single_purchase": "Only one purchase in the last 12 months"}


BANDS = ("top 20%", "next 30%", "lower 50%")


def band(p, cutoffs: dict[str, float]) -> np.ndarray:
    """Relative risk band against the training population.

    Bands are ranks, not verdicts: in this business more than half of active
    customers lapse in any 90 days, so "lower 50%" can still mean a 60% churn
    probability. Use churn_probability for expected counts, bands for priority.
    """
    p = np.asarray(p, float)
    return np.where(p >= cutoffs["high"], BANDS[0], np.where(p >= cutoffs["medium"], BANDS[1], BANDS[2]))


def percentile(art: LogisticArtifact, p) -> np.ndarray:
    """Share of the training population with a lower score, 0-100."""
    q = np.asarray(art.reference["score_sample"], float)
    return np.interp(np.asarray(p, float), q, np.linspace(0, 100, len(q)))


def top_reasons(art: LogisticArtifact, x: pd.DataFrame, k: int = 2) -> list[list[str]]:
    """Up to k plain-language reasons this customer's risk is above average (see REASON_GROUPS)."""
    names = art.features
    contrib = art.contributions(x).to_numpy()
    risky = np.sign(art.standardized(x)) == np.array([RISKY_DIRECTION[f] for f in names])
    # Per group: total contribution, and the best risk-raising input (or -1 if none).
    totals, best = [], []
    for cols in REASON_GROUPS.values():
        idx = [names.index(c) for c in cols]
        totals.append(contrib[:, idx].sum(axis=1))
        cand = np.where((contrib[:, idx] > 0) & risky[:, idx], contrib[:, idx], -np.inf)
        best.append(np.where(np.isfinite(cand.max(axis=1)), np.array(idx)[cand.argmax(axis=1)], -1))
    totals, best = np.column_stack(totals), np.column_stack(best)
    totals = np.where((totals >= MIN_REASON) & (best >= 0), totals, -np.inf)
    out = []
    for row_t, row_b in zip(totals, best, strict=True):
        reasons = []
        for g in np.argsort(-row_t)[:k]:
            if not np.isfinite(row_t[g]):
                break
            f = names[row_b[g]]
            word = "" if f == "single_purchase" else f": {'high' if RISKY_DIRECTION[f] > 0 else 'low'}"
            reasons.append(LABELS[f] + word)
        out.append(reasons)
    return out


def score_frame(art: LogisticArtifact, x: pd.DataFrame) -> pd.DataFrame:
    problems = check_features(x)
    if problems:
        raise ValueError(f"feature checks failed: {problems}")
    p = art.predict_proba(x)
    out = pd.DataFrame({"CustomerID": x["CustomerID"].to_numpy(), "churn_probability": p})
    out["risk_percentile"] = percentile(art, p).round(1)
    out["risk_band"] = band(p, art.metadata["risk_cutoffs"])
    out["top_reasons"] = top_reasons(art, x)
    return out.sort_values("churn_probability", ascending=False, ignore_index=True)
