"""Drift checks and the retraining rule.

Two kinds of evidence arrive at different speeds:

* Inputs and scores are available the day we score. Their drift (PSI against
  the training reference) is an early warning, but drift alone does not prove
  the model got worse.
* Outcomes arrive 90 days later. Matured AUC and calibration on the newest
  labelled snapshot say whether the model actually got worse.

So the rule has two levels. Input or score drift raises "investigate": a
person looks at what changed before anything is redeployed. Evidence from
matured outcomes (ranking quality dropped, or calibration out of band) raises
"retrain". The scheduled monthly retrain runs regardless; notebooks/03 shows
why on this data the schedule, not the triggers, does most of the work.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

EPS = 1e-4


def quantile_edges(reference, n_bins: int = 10) -> list[float]:
    ref = np.asarray(reference, dtype=float)
    ref = ref[~np.isnan(ref)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1))[1:-1])
    return edges.tolist()


def psi(reference, current, edges: list[float] | None = None, n_bins: int = 10) -> float:
    """Population stability index. Missing values get their own bin.

    Common reading: under 0.1 stable, 0.1-0.25 moderate shift, over 0.25 large.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if edges is None:
        edges = quantile_edges(ref, n_bins)

    def shares(x):
        nan = np.isnan(x)
        idx = np.searchsorted(edges, x[~nan], side="right")
        counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
        counts = np.append(counts, nan.sum())
        return np.clip(counts / max(1, len(x)), EPS, None)

    p, q = shares(ref), shares(cur)
    return float(np.sum((q - p) * np.log(q / p)))


@dataclass
class Thresholds:
    score_psi_retrain: float = 0.25
    feature_psi_retrain: float = 0.25
    auc_drop_retrain: float = 0.03
    calibration_low: float = 0.90
    calibration_high: float = 1.10


@dataclass
class Decision:
    action: str  # "none", "investigate" or "retrain"
    reasons: list[str] = field(default_factory=list)


def decide(
    score_psi: float,
    feature_psi: dict[str, float],
    matured_auc: float | None,
    reference_auc: float,
    matured_calibration: float | None,
    th: Thresholds | None = None,
) -> Decision:
    """Turn monitoring numbers into one action, with the reasons spelled out."""
    th = th or Thresholds()
    evidence, alerts = [], []
    if matured_auc is not None and reference_auc - matured_auc > th.auc_drop_retrain:
        evidence.append(f"matured AUC {matured_auc:.3f} is {reference_auc - matured_auc:.3f} below reference")
    if matured_calibration is not None and not (
        th.calibration_low <= matured_calibration <= th.calibration_high
    ):
        evidence.append(
            f"calibration ratio {matured_calibration:.2f} outside {th.calibration_low}-{th.calibration_high}"
        )
    if score_psi > th.score_psi_retrain:
        alerts.append(f"score PSI {score_psi:.2f} > {th.score_psi_retrain}")
    shifted = {k: v for k, v in feature_psi.items() if v > th.feature_psi_retrain}
    if shifted:
        worst = max(shifted, key=shifted.get)
        alerts.append(
            f"{len(shifted)} feature(s) with PSI > {th.feature_psi_retrain} "
            f"(worst {worst} {shifted[worst]:.2f})"
        )
    if evidence:
        return Decision("retrain", evidence + alerts)
    if alerts:
        return Decision("investigate", alerts)
    return Decision("none", [])


def reference_profile(x: pd.DataFrame, scores, features: list[str]) -> dict:
    """What the training data looked like, stored inside the model artifact."""
    return {
        "score_edges": quantile_edges(scores),
        "score_sample": np.quantile(np.asarray(scores, float), np.linspace(0, 1, 201)).tolist(),
        "features": {
            f: {
                "edges": quantile_edges(x[f].to_numpy(float)),
                "sample": np.nanquantile(x[f].to_numpy(float), np.linspace(0, 1, 201)).tolist()
                if x[f].notna().any()
                else [],
                "missing_share": float(x[f].isna().mean()),
            }
            for f in features
        },
    }


def _expand(profile_sample: list[float], missing_share: float, n: int = 2000) -> np.ndarray:
    """Rebuild a reference distribution from its stored quantiles."""
    q = np.asarray(profile_sample, dtype=float)
    n_nan = int(round(missing_share * n))
    vals = np.interp(np.linspace(0, 1, n - n_nan), np.linspace(0, 1, len(q)), q) if len(q) else np.array([])
    return np.concatenate([vals, np.full(n_nan, np.nan)])


def drift(reference: dict, x: pd.DataFrame, scores) -> tuple[float, dict[str, float]]:
    """Score PSI and per-feature PSI of a scoring batch against the stored reference."""
    s_ref = _expand(reference["score_sample"], 0.0)
    score_psi = psi(s_ref, np.asarray(scores, float), reference["score_edges"])
    feats = {}
    for f, prof in reference["features"].items():
        ref = _expand(prof["sample"], prof["missing_share"])
        feats[f] = psi(ref, x[f].to_numpy(float), prof["edges"])
    return score_psi, feats
