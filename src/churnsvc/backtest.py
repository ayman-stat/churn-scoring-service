"""Replay a year of monthly operations to compare retraining policies.

Every month T from the first deploy date: score the snapshot at T with the
model the policy has at that moment, then, once the outcomes are in, measure
how good those scores were. A policy may only use information available at T:
training labels at least 90 days old, input drift at T, and the deployed
model's matured AUC and calibration on the snapshot at T - 90 days (only once
that snapshot was scored by the deployed model, i.e. 90+ days after deploy).
"""

from __future__ import annotations

import pandas as pd

from churnsvc.artifact import LogisticArtifact
from churnsvc.features import FEATURES, HORIZON_DAYS
from churnsvc.model import fit_for_deploy, make_logistic, score_metrics
from churnsvc.monitor import Thresholds, decide, drift, reference_profile


def _fit(snaps, deploy) -> LogisticArtifact:
    art = LogisticArtifact.from_calibrated(fit_for_deploy(make_logistic(), snaps, deploy))
    train = snaps[snaps["as_of"] <= pd.Timestamp(deploy) - pd.Timedelta(days=HORIZON_DAYS)]
    newest = train[train["as_of"] == train["as_of"].max()]
    art.reference = reference_profile(train, art.predict_proba(train), FEATURES)
    art.metadata = {
        "deploy_date": str(pd.Timestamp(deploy).date()),
        "reference_auc": score_metrics(newest["churned"], art.predict_proba(newest)).auc,
    }
    return art


def run(
    snaps: pd.DataFrame, first_deploy: str, last_month: str, th: Thresholds | None = None
) -> pd.DataFrame:
    months = pd.date_range(first_deploy, last_month, freq="MS")
    frozen = _fit(snaps, months[0])
    triggered = frozen
    rows = []
    for t in months:
        current = snaps[snaps["as_of"] == t]
        monthly = _fit(snaps, t)

        # What the triggered policy can see at t: drift now, outcomes from t - 90 days.
        lag = t - pd.Timedelta(days=HORIZON_DAYS)
        lag_snap = snaps[snaps["as_of"] == lag.to_period("M").to_timestamp()]
        matured_auc = matured_cal = None
        if not lag_snap.empty and lag_snap["as_of"].iloc[0] >= pd.Timestamp(
            triggered.metadata["deploy_date"]
        ):
            m = score_metrics(lag_snap["churned"], triggered.predict_proba(lag_snap))
            matured_auc, matured_cal = m.auc, m.calibration_ratio
        s_psi, f_psi = drift(triggered.reference, current, triggered.predict_proba(current))
        decision = decide(s_psi, f_psi, matured_auc, triggered.metadata["reference_auc"], matured_cal, th)
        action = "first deploy" if t == months[0] else decision.action
        if action == "retrain":
            triggered = monthly

        for name, art in [
            ("frozen", frozen),
            ("monthly retrain", monthly),
            ("retrain on trigger", triggered),
        ]:
            m = score_metrics(current["churned"], art.predict_proba(current))
            rows.append(
                {
                    "month": t.date(),
                    "policy": name,
                    "model_from": art.metadata["deploy_date"],
                    "auc": m.auc,
                    "brier": m.brier,
                    "calibration_ratio": m.calibration_ratio,
                    "score_psi": s_psi if name == "retrain on trigger" else None,
                    "action": action if name == "retrain on trigger" else None,
                    "reasons": "; ".join(decision.reasons)
                    if name == "retrain on trigger" and t != months[0]
                    else None,
                }
            )
    return pd.DataFrame(rows)
