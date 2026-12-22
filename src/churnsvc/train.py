"""Monthly training job: fit, calibrate, check, export, track."""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import numpy as np
import pandas as pd

from churnsvc.artifact import LogisticArtifact
from churnsvc.features import FEATURES, check_features
from churnsvc.model import (
    RecencyRule,
    design_matrix,
    fit_for_deploy,
    make_logistic,
    matured_snapshots,
    score_metrics,
)
from churnsvc.monitor import reference_profile

# Quality gate on the newest matured snapshot (held out of the fit): the model
# must reach MIN_AUC and beat the recency rule by MIN_LIFT, or it is not exported.
MIN_AUC = 0.70
MIN_LIFT = 0.02


def risk_cutoffs(scores) -> dict[str, float]:
    """Top 20% of the reference population is "high", the next 30% "medium"."""
    s = np.asarray(scores, float)
    return {"high": float(np.quantile(s, 0.8)), "medium": float(np.quantile(s, 0.5))}


def train(
    snaps: pd.DataFrame,
    deploy_date: str,
    out_dir: str | Path = "models",
    tracking_uri: str | None = None,
    register: bool = True,
    min_lift: float = MIN_LIFT,
) -> tuple[LogisticArtifact, Path]:
    deploy = pd.Timestamp(deploy_date)
    problems = check_features(snaps)
    if problems:
        raise ValueError(f"feature checks failed: {problems}")

    matured = matured_snapshots(snaps, deploy)
    newest = matured["as_of"].max()
    holdout = matured[matured["as_of"] == newest]

    model = fit_for_deploy(make_logistic(), snaps, deploy)
    art = LogisticArtifact.from_calibrated(model)

    # The base model never saw the newest matured snapshot, so its AUC there is an
    # honest out-of-time check. Platt scaling is monotone and leaves AUC unchanged;
    # calibration on that snapshot is ~1 by construction, so it is not reported.
    m = score_metrics(holdout["churned"], art.predict_proba(holdout))
    rule = score_metrics(holdout["churned"], RecencyRule().predict_proba(holdout)[:, 1])
    if m.auc < MIN_AUC or m.auc < rule.auc + min_lift:
        raise RuntimeError(
            f"quality gate: AUC {m.auc:.3f} on {newest.date()} (recency rule {rule.auc:.3f}); "
            f"needs at least {MIN_AUC} and {min_lift:+.2f} over the rule"
        )

    p_all = art.predict_proba(matured)
    art.reference = reference_profile(matured, p_all, FEATURES)
    art.metadata = {
        "model": "calibrated logistic regression",
        "deploy_date": str(deploy.date()),
        "fit_on": [str(d.date()) for d in sorted(matured["as_of"].unique()) if d < newest],
        "calibrated_on": str(newest.date()),
        "fit_rows": int((matured["as_of"] < newest).sum()),
        "reference_auc": round(m.auc, 4),
        "recency_rule_auc": round(rule.auc, 4),
        "risk_cutoffs": risk_cutoffs(p_all),
        "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "label": "no purchase in the 90 days after the scoring date",
    }
    path = art.save(Path(out_dir) / str(deploy.date()) / "model.json")
    _track(art, path, model, holdout, tracking_uri, register)
    return art, path


def _track(art, path, model, holdout, tracking_uri, register) -> None:
    """Log the run to MLflow when it is installed; training still works without it."""
    try:
        import mlflow
    except ImportError:
        return
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("churn-scoring")
    md = art.metadata
    with mlflow.start_run(run_name=f"deploy-{md['deploy_date']}"):
        mlflow.log_params(
            {
                "deploy_date": md["deploy_date"],
                "calibrated_on": md["calibrated_on"],
                "n_fit_snapshots": len(md["fit_on"]),
                "fit_rows": md["fit_rows"],
                "model": md["model"],
                "alpha": model.calibrated_classifiers_[0].estimator.estimator.named_steps["clf"].alpha,
            }
        )
        mlflow.log_metrics({"holdout_auc": md["reference_auc"], "recency_rule_auc": md["recency_rule_auc"]})
        mlflow.log_artifact(str(path), artifact_path="model")
        if register:
            from churnsvc.mlflow_model import log_and_register

            log_and_register(path, design_matrix(holdout.head(5)))
