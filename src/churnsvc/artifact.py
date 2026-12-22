"""The deployed model as plain JSON: no pickle, no scikit-learn needed to score.

The chosen model is a calibrated logistic regression, so the whole scoring
function is a handful of numbers: imputation medians, a log transform, the
scaler, the coefficients and the two Platt calibration constants. Storing
those instead of a pickled pipeline means the artifact is small, readable in a
code review, safe to load, and independent of the library version that
trained it. tests/test_model.py checks it matches scikit-learn exactly.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from churnsvc.features import HEAVY_TAILED, MODEL_FEATURES


@dataclass
class LogisticArtifact:
    features: list[str]
    log_features: list[str]
    impute: dict[str, float]
    mean: list[float]
    scale: list[float]
    coef: list[float]
    intercept: float
    platt_a: float
    platt_b: float
    metadata: dict = field(default_factory=dict)
    reference: dict = field(default_factory=dict)

    # ---- scoring ------------------------------------------------------------------
    def _matrix(self, x: pd.DataFrame) -> np.ndarray:
        x = x.copy()
        if "single_purchase" not in x.columns:
            x["single_purchase"] = x["avg_gap_days"].isna().astype(float)
        cols = []
        for f in self.features:
            v = pd.to_numeric(x[f], errors="coerce").astype(float).to_numpy()
            if f in self.impute:
                v = np.where(np.isnan(v), self.impute[f], v)
            if f in self.log_features:
                v = np.sign(v) * np.log1p(np.abs(v))
            cols.append(v)
        return np.column_stack(cols)

    def standardized(self, x: pd.DataFrame) -> np.ndarray:
        return (self._matrix(x) - np.asarray(self.mean)) / np.asarray(self.scale)

    def decision_function(self, x: pd.DataFrame) -> np.ndarray:
        return self.standardized(x) @ np.asarray(self.coef) + self.intercept

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of no purchase in the next 90 days."""
        f = self.decision_function(x)
        return 1.0 / (1.0 + np.exp(self.platt_a * f + self.platt_b))

    def contributions(self, x: pd.DataFrame) -> pd.DataFrame:
        """Per-feature contribution to the log-odds, relative to an average customer."""
        return pd.DataFrame(
            self.standardized(x) * np.asarray(self.coef), columns=self.features, index=x.index
        )

    # ---- persistence --------------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, default=float), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> LogisticArtifact:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    # ---- export from scikit-learn -------------------------------------------------
    @classmethod
    def from_calibrated(cls, calibrated, metadata: dict | None = None) -> LogisticArtifact:
        """Read the numbers out of CalibratedClassifierCV(FrozenEstimator(make_logistic()))."""
        cc = calibrated.calibrated_classifiers_[0]
        pipe = cc.estimator.estimator if hasattr(cc.estimator, "estimator") else cc.estimator
        prep = pipe.named_steps["prep"]
        log_pipe = prep.named_transformers_["log"]
        medians = dict(zip(HEAVY_TAILED, log_pipe.named_steps["impute"].statistics_.tolist(), strict=True))
        # ColumnTransformer output order: log block first, then passthrough.
        # Platt scaling: p = 1 / (1 + exp(a * f + b)), scikit-learn's convention.
        other = [c for c in MODEL_FEATURES if c not in HEAVY_TAILED]
        order = [*HEAVY_TAILED, *other]
        scaler, clf = pipe.named_steps["scale"], pipe.named_steps["clf"]
        cal = cc.calibrators[0]
        return cls(
            features=order,
            log_features=list(HEAVY_TAILED),
            impute=medians,
            mean=scaler.mean_.tolist(),
            scale=scaler.scale_.tolist(),
            coef=clf.coef_[0].tolist(),
            intercept=float(clf.intercept_[0]),
            platt_a=float(cal.a_),
            platt_b=float(cal.b_),
            metadata=metadata or {},
        )
