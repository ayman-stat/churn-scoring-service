import importlib
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churnsvc.score import score_frame


def _app_with_model(path):
    import churnsvc.api as api

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("CHURNSVC_MODEL", str(path))
        importlib.reload(api)
    return api.app


@pytest.fixture(scope="module")
def client(artifact):
    _, path = artifact
    with TestClient(_app_with_model(path)) as c:
        yield c


def test_service_refuses_to_start_without_a_model(tmp_path):
    app = _app_with_model(tmp_path / "missing.json")
    with pytest.raises(RuntimeError, match="model file not found"), TestClient(app):
        pass


def _payload(snaps, n=3):
    rows = snaps[snaps["as_of"] == "2011-06-01"].head(n)
    out = []
    for r in rows.to_dict("records"):
        c = {
            k: r[k]
            for k in [
                "recency_days",
                "tenure_days",
                "spend_90",
                "spend_365",
                "spend_prev_90",
                "avg_order_value_365",
                "cancel_share_365",
            ]
        }
        c.update({k: int(r[k]) for k in ["orders_90", "orders_365", "active_months_365", "products_365"]})
        c["avg_gap_days"] = None if pd.isna(r["avg_gap_days"]) else r["avg_gap_days"]
        c["last_gap_days"] = None if pd.isna(r["last_gap_days"]) else r["last_gap_days"]
        c["customer_id"] = str(int(r["CustomerID"]))
        out.append(c)
    return rows, out


def test_health_and_model_info(client, artifact):
    assert client.get("/health").json() == {"status": "ok", "model_version": "2011-06-01"}
    info = client.get("/model").json()
    assert info["deploy_date"] == "2011-06-01" and "recency_days" in info["features"]


def test_score_matches_batch_scoring(client, artifact, snaps):
    art, _ = artifact
    rows, customers = _payload(snaps, 5)
    res = client.post("/score", json={"customers": customers})
    assert res.status_code == 200
    got = {s["customer_id"]: s for s in res.json()["scores"]}
    batch = score_frame(art, rows).set_index("CustomerID")
    for cid, s in got.items():
        assert s["churn_probability"] == pytest.approx(batch.loc[int(cid), "churn_probability"], abs=1e-4)
        assert s["risk_band"] in {"top 20%", "next 30%", "lower 50%"}
        assert 0 <= s["risk_percentile"] <= 100


@pytest.mark.parametrize(
    "patch",
    [
        {"recency_days": -1},
        {"orders_365": 0},
        {"spend_90": -5.0},
        {"unknown_field": 1},
        {"is_uk": 1},  # computed for monitoring, not a model input
        {"cancel_share_365": 1.5},
        {"products_365": 0},
    ],
)
def test_bad_input_is_rejected(client, snaps, patch):
    _, customers = _payload(snaps, 1)
    customers[0].update(patch)
    assert client.post("/score", json={"customers": customers}).status_code == 422


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
@pytest.mark.parametrize("field", ["spend_90", "recency_days"])
def test_non_finite_numbers_are_rejected(client, snaps, field, value):
    _, customers = _payload(snaps, 1)
    customers[0][field] = "__X__"
    body = json.dumps({"customers": customers}).replace('"__X__"', value)
    res = client.post("/score", content=body, headers={"Content-Type": "application/json"})
    assert res.status_code == 422, res.text


@pytest.mark.parametrize(
    "patch",
    [
        lambda c: {"orders_90": c["orders_365"] + 1},
        lambda c: {"active_months_365": c["orders_365"] + 1},
        lambda c: {"recency_days": min(365.0, c["tenure_days"] + 10)},
        lambda c: {"spend_90": c["spend_365"] + 100},
        lambda c: {"avg_order_value_365": c["avg_order_value_365"] * 3 + 10},
    ],
)
def test_impossible_combinations_are_rejected(client, snaps, patch):
    _, customers = _payload(snaps, 1)
    customers[0].update(patch(customers[0]))
    assert client.post("/score", json={"customers": customers}).status_code == 422


def test_gap_fields_must_match_purchase_count(client, snaps):
    _, customers = _payload(snaps, 1)
    c = customers[0]
    c.update(orders_365=1, avg_gap_days=10.0, last_gap_days=10.0)
    assert client.post("/score", json={"customers": [c]}).status_code == 422
    c.update(orders_365=4, avg_gap_days=None, last_gap_days=None)
    assert client.post("/score", json={"customers": [c]}).status_code == 422


def test_empty_and_oversized_batches_are_rejected(client, snaps):
    _, customers = _payload(snaps, 1)
    assert client.post("/score", json={"customers": []}).status_code == 422
    assert client.post("/score", json={"customers": customers * 1001}).status_code == 422


def test_model_file_is_plain_json(artifact):
    _, path = artifact
    meta = json.loads(path.read_text())["metadata"]
    assert meta["label"].startswith("no purchase in the 90 days")
    assert meta["calibrated_on"] == "2011-03-01"  # newest matured snapshot for a 1 Jun deploy
    assert meta["fit_on"][-1] == "2011-02-01"  # held out of the fit


def test_reasons_only_point_in_the_risk_raising_direction(artifact, snaps):
    from churnsvc.score import LABELS, RISKY_DIRECTION, top_reasons

    art, _ = artifact
    allowed = {LABELS["single_purchase"]} | {
        f"{LABELS[f]}: {'high' if d > 0 else 'low'}"
        for f, d in RISKY_DIRECTION.items()
        if f != "single_purchase"
    }
    reasons = top_reasons(art, snaps[snaps["as_of"] == "2011-06-01"])
    assert all(len(r) <= 2 for r in reasons)
    assert {x for r in reasons for x in r} <= allowed
