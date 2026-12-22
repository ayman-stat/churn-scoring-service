import numpy as np
import pytest

from churnsvc.monitor import decide, drift, psi


def test_psi_near_zero_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=20000), rng.normal(size=20000)
    assert psi(a, b) < 0.01
    assert psi(a, rng.normal(1.0, 1, 20000)) > 0.25


def test_psi_counts_missing_values_as_their_own_bin():
    rng = np.random.default_rng(2)
    a = rng.normal(size=5000)
    b = a.copy()
    b[:1500] = np.nan
    assert psi(a, b) > 0.25


@pytest.mark.parametrize(
    ("kwargs", "action"),
    [
        (dict(score_psi=0.05, feature_psi={"x": 0.05}, matured_auc=0.80, matured_calibration=1.0), "none"),
        (
            dict(score_psi=0.30, feature_psi={"x": 0.05}, matured_auc=None, matured_calibration=None),
            "investigate",
        ),
        (
            dict(score_psi=0.05, feature_psi={"x": 0.40}, matured_auc=0.80, matured_calibration=1.0),
            "investigate",
        ),
        (dict(score_psi=0.05, feature_psi={}, matured_auc=0.74, matured_calibration=1.0), "retrain"),
        (dict(score_psi=0.05, feature_psi={}, matured_auc=0.80, matured_calibration=1.2), "retrain"),
    ],
)
def test_decision_levels(kwargs, action):
    d = decide(reference_auc=0.80, **kwargs)
    assert d.action == action
    assert (d.reasons == []) == (action == "none")


def test_drift_against_the_stored_reference(artifact, snaps):
    art, _ = artifact
    same = snaps[snaps["as_of"] <= "2011-03-01"]
    s_psi, f_psi = drift(art.reference, same, art.predict_proba(same))
    assert s_psi < 0.05 and max(f_psi.values()) < 0.1
    shifted = same.copy()
    shifted["recency_days"] = np.minimum(shifted["recency_days"] * 3, 365)
    _, f_psi2 = drift(art.reference, shifted, art.predict_proba(shifted))
    assert f_psi2["recency_days"] > 0.25
