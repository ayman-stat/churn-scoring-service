"""Candidate models, the training window rule and evaluation metrics.

Shared by notebooks/02_modelling.ipynb (where the choices are made and
explained) and by the training pipeline (which repeats them every month).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from churnsvc.features import HEAVY_TAILED, HORIZON_DAYS, MODEL_FEATURES, add_missing_flags


def _signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def design_matrix(snap: pd.DataFrame) -> pd.DataFrame:
    return add_missing_flags(snap)[MODEL_FEATURES]


class RecencyRule(BaseEstimator, ClassifierMixin):
    """The rule a CRM team would use without a model: longer since last purchase, higher risk."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        r = np.asarray(X["recency_days"], dtype=float) / 365.0
        return np.column_stack([1 - r, r])


def make_logistic(alpha: float = 10.0) -> Pipeline:
    """Logistic regression on log-transformed counts and spend; alpha = 1 / C (L2 strength)."""
    other = [c for c in MODEL_FEATURES if c not in HEAVY_TAILED]
    prep = ColumnTransformer(
        [
            (
                "log",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("log", FunctionTransformer(_signed_log, feature_names_out="one-to-one")),
                    ]
                ),
                HEAVY_TAILED,
            ),
            ("raw", "passthrough", other),
        ]
    )
    return Pipeline(
        [("prep", prep), ("scale", StandardScaler()), ("clf", LogisticRegression(alpha=alpha, max_iter=2000))]
    )


def make_gbm(**params) -> HistGradientBoostingClassifier:
    base = dict(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=100,
        l2_regularization=1.0,
        random_state=0,
    )
    base.update(params)
    return HistGradientBoostingClassifier(**base)


def matured_snapshots(snaps: pd.DataFrame, deploy_date) -> pd.DataFrame:
    """Snapshots whose label is fully observed by `deploy_date`.

    A model trained on deploy_date can only learn from outcomes that have
    already happened, so its newest training snapshot is deploy_date - 90 days.
    """
    cutoff = pd.Timestamp(deploy_date) - pd.Timedelta(days=HORIZON_DAYS)
    out = snaps[snaps["as_of"] <= cutoff]
    if out.empty:
        raise ValueError(f"no matured snapshots before {pd.Timestamp(deploy_date).date()}")
    return out


def fit_for_deploy(estimator, snaps: pd.DataFrame, deploy_date, calibrate: bool = True):
    """Fit on matured snapshots; recalibrate on the newest one (Platt scaling).

    The newest matured snapshot is held out of the fit and used only to map
    scores to probabilities. Churn moves with the season, so the most recent
    base rate is the best available estimate of the next one.
    """
    train = matured_snapshots(snaps, deploy_date)
    if not calibrate:
        return clone(estimator).fit(design_matrix(train), train["churned"])
    newest = train["as_of"].max()
    fit_part, cal_part = train[train["as_of"] < newest], train[train["as_of"] == newest]
    if fit_part.empty:
        raise ValueError("need at least two matured snapshots to fit and calibrate")
    model = clone(estimator).fit(design_matrix(fit_part), fit_part["churned"])
    cal = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
    return cal.fit(design_matrix(cal_part), cal_part["churned"])


@dataclass(frozen=True)
class Scores:
    auc: float
    pr_auc: float
    brier: float
    mean_pred: float
    churn_rate: float
    top_decile_churn: float
    capture_top30: float

    @property
    def calibration_ratio(self) -> float:
        return self.mean_pred / self.churn_rate


def score_metrics(y, p) -> Scores:
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    order = np.argsort(-p, kind="stable")
    n = len(y)
    top10 = y[order[: max(1, n // 10)]]
    top30 = y[order[: max(1, int(0.3 * n))]]
    return Scores(
        auc=float(roc_auc_score(y, p)),
        pr_auc=float(average_precision_score(y, p)),
        brier=float(brier_score_loss(y, np.clip(p, 0, 1))),
        mean_pred=float(p.mean()),
        churn_rate=float(y.mean()),
        top_decile_churn=float(top10.mean()),
        capture_top30=float(top30.sum() / max(1, y.sum())),
    )


def bootstrap_auc_diff(y, p_a, p_b, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """AUC(a) - AUC(b) on the same customers, with a 95% percentile interval."""
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b)), float(lo), float(hi)


def bootstrap_auc(y, p, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], p[i]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
