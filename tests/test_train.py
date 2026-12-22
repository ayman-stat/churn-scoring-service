import pandas as pd
import pytest

from churnsvc.train import train


def test_quality_gate_refuses_a_model_no_better_than_the_recency_rule(snaps, tmp_path):
    # On the synthetic data recency alone is about as good as the model (see conftest).
    with pytest.raises(RuntimeError, match="recency rule"):
        train(
            snaps,
            "2011-06-01",
            out_dir=tmp_path,
            register=False,
            tracking_uri=f"sqlite:///{tmp_path / 'm.db'}",
        )


def test_quality_gate_refuses_a_model_without_signal(snaps, tmp_path):
    noise = snaps.copy()
    noise["churned"] = noise["churned"].sample(frac=1, random_state=0).to_numpy()
    with pytest.raises(RuntimeError, match="quality gate"):
        train(
            noise,
            "2011-06-01",
            out_dir=tmp_path,
            register=False,
            min_lift=-1.0,
            tracking_uri=f"sqlite:///{tmp_path / 'm.db'}",
        )


def test_snapshot_invariants_hold(snaps):
    assert (snaps["spend_90"] <= snaps["spend_365"] + 1e-6).all()
    assert (snaps["spend_prev_90"] <= snaps["spend_365"] + 1e-6).all()
    assert (snaps["orders_90"] <= snaps["orders_365"]).all()
    assert ((snaps["orders_90"] > 0) == (snaps["recency_days"] < 90)).all()
    assert pd.api.types.is_datetime64_any_dtype(snaps["as_of"])
