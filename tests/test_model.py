import numpy as np
import pandas as pd
import pytest

from churnsvc.artifact import LogisticArtifact
from churnsvc.model import (
    RecencyRule,
    design_matrix,
    fit_for_deploy,
    make_logistic,
    matured_snapshots,
    score_metrics,
)


def test_matured_snapshots_respect_the_horizon(snaps):
    m = matured_snapshots(snaps, "2011-06-01")
    assert m["as_of"].max() == pd.Timestamp("2011-03-01")  # 1 Jun - 90 days = 3 Mar
    with pytest.raises(ValueError):
        matured_snapshots(snaps, "2011-01-01")


def test_training_never_reads_immature_labels(snaps):
    """Scrambling labels that were not yet known at deploy time must not change the model."""
    deploy = "2011-06-01"
    p1 = fit_for_deploy(make_logistic(), snaps, deploy).predict_proba(design_matrix(snaps))[:, 1]
    tampered = snaps.copy()
    late = tampered["as_of"] > pd.Timestamp("2011-03-03")
    tampered.loc[late, "churned"] = 1 - tampered.loc[late, "churned"]
    p2 = fit_for_deploy(make_logistic(), tampered, deploy).predict_proba(design_matrix(snaps))[:, 1]
    np.testing.assert_allclose(p1, p2)


def test_model_learns_signal_and_is_calibrated_out_of_time(snaps):
    """On the synthetic data the label depends on purchase rate and lapse, so a working pipeline
    must rank well above chance and predict the churn rate of a month it never saw."""
    deploy = "2011-06-01"
    test = snaps[snaps["as_of"] == deploy]
    X, y = design_matrix(test), test["churned"]
    s = score_metrics(y, fit_for_deploy(make_logistic(), snaps, deploy).predict_proba(X)[:, 1])
    assert s.auc > 0.75
    assert 0.85 < s.calibration_ratio < 1.15
    rule = score_metrics(y, RecencyRule().fit(X, y).predict_proba(X)[:, 1])
    assert s.brier < rule.brier  # the rule ranks but does not give probabilities


def test_metrics_on_a_known_case():
    y = np.array([1, 1, 0, 0])
    s = score_metrics(y, [0.9, 0.8, 0.2, 0.1])
    assert s.auc == 1.0 and s.brier == pytest.approx(0.025)
    assert s.calibration_ratio == pytest.approx(1.0)


def test_json_artifact_reproduces_scikit_learn(snaps, tmp_path):
    model = fit_for_deploy(make_logistic(), snaps, "2011-06-01")
    art = LogisticArtifact.from_calibrated(model)
    x = snaps[snaps["as_of"] == "2011-06-01"]
    np.testing.assert_allclose(art.predict_proba(x), model.predict_proba(design_matrix(x))[:, 1], atol=1e-10)
    loaded = LogisticArtifact.load(art.save(tmp_path / "m.json"))
    np.testing.assert_allclose(loaded.predict_proba(x), art.predict_proba(x))
    # contributions add up to the linear score
    np.testing.assert_allclose(art.contributions(x).sum(axis=1) + art.intercept, art.decision_function(x))
