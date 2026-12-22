import numpy as np
import pandas as pd
import pytest

from churnsvc.data import clean
from churnsvc.features import FEATURES, build_snapshot, check_features


def test_clean_applies_each_rule():
    raw = pd.DataFrame(
        {
            "Invoice": ["1", "1", "2", "3", "4", "C5", "6"],
            "StockCode": ["A", "A", "A", "POST", "A", "A", "GIFT_0001_10"],
            "Quantity": [1, 1, 1, 1, 1, -1, 1],
            "InvoiceDate": pd.to_datetime(["2011-01-01"] * 7),
            "Price": [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            "CustomerID": [1.0, 1.0, 1.0, 1.0, np.nan, 1.0, 1.0],
            "Country": ["United Kingdom"] * 7,
        }
    )
    out = clean(raw)
    # kept: invoice 1 once (duplicate dropped) and cancellation C5
    assert out["Invoice"].tolist() == ["1", "C5"]
    assert out["is_cancel"].tolist() == [False, True]
    assert out["revenue"].tolist() == [1.0, -1.0]
    assert out["CustomerID"].dtype.kind == "i"


def _toy():
    rows = [  # customer 1: three purchases before the snapshot, one after
        ("1", "A", 2, "2010-09-01", 5.0, 1),
        ("2", "B", 1, "2010-11-15", 10.0, 1),
        ("3", "A", 1, "2011-01-10", 4.0, 1),
        ("9", "A", 1, "2011-02-20", 4.0, 1),
        # customer 2: one purchase before, nothing after
        ("4", "C", 3, "2010-12-20", 2.0, 2),
        # customer 3: only bought more than a year before; not in the population
        ("5", "A", 1, "2009-12-15", 1.0, 3),
    ]
    df = pd.DataFrame(
        rows, columns=["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "CustomerID"]
    )
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Country"] = "United Kingdom"
    df["is_cancel"] = False
    df["revenue"] = df["Quantity"] * df["Price"]
    return df


def test_snapshot_values_by_hand():
    snap = build_snapshot(_toy(), "2011-02-01").set_index("CustomerID")
    assert set(snap.index) == {1, 2}
    c1 = snap.loc[1]
    assert c1["recency_days"] == 22  # 10 Jan -> 1 Feb
    assert c1["orders_365"] == 3 and c1["orders_90"] == 2
    assert c1["spend_365"] == 24.0 and c1["spend_90"] == 14.0
    assert c1["tenure_days"] == 153  # 1 Sep -> 1 Feb
    assert c1["avg_gap_days"] == pytest.approx((75 + 56) / 2)
    assert c1["last_gap_days"] == 56
    assert c1["churned"] == 0  # bought on 20 Feb
    c2 = snap.loc[2]
    assert c2["orders_365"] == 1 and np.isnan(c2["avg_gap_days"])
    assert c2["churned"] == 1


def test_features_ignore_the_future(lines):
    t = pd.Timestamp("2011-03-01")
    before = build_snapshot(lines, t, with_label=False)
    # Add a burst of purchases on and after t for every customer: features must not move.
    extra = lines[lines["InvoiceDate"] < t].groupby("CustomerID").tail(1).copy()
    extra["InvoiceDate"] = t + pd.Timedelta(hours=1)
    extra["Invoice"] = "F" + extra["Invoice"]
    after = build_snapshot(pd.concat([lines, extra]), t, with_label=False)
    pd.testing.assert_frame_equal(before, after)


def test_label_needs_a_full_horizon(lines):
    with pytest.raises(ValueError, match="label not observed"):
        build_snapshot(lines, "2011-10-01")
    build_snapshot(lines, "2011-10-01", with_label=False)  # scoring still works


def test_needs_a_year_of_history(lines):
    with pytest.raises(ValueError, match="history"):
        build_snapshot(lines, "2010-06-01")


def test_checks_pass_on_real_snapshots_and_catch_bad_rows(snaps):
    assert check_features(snaps) == []
    bad = snaps.head(5).copy()
    bad.loc[bad.index[0], "recency_days"] = -1
    assert "negative counts or durations" in check_features(bad)
    assert check_features(bad.drop(columns=["is_uk"]))[0].startswith("missing columns")
    assert set(FEATURES) <= set(snaps.columns)


def test_cancelled_order_does_not_count_as_spend():
    df = _toy()
    big = pd.DataFrame(
        {
            "Invoice": ["7", "C8"],
            "StockCode": ["Z", "Z"],
            "Quantity": [1000, -1000],
            "InvoiceDate": pd.to_datetime(["2010-12-01 10:00", "2010-12-01 10:20"]),
            "Price": [50.0, 50.0],
            "CustomerID": [2, 2],
            "Country": "United Kingdom",
            "is_cancel": [False, True],
        }
    )
    big["revenue"] = big["Quantity"] * big["Price"]
    snap = build_snapshot(pd.concat([df, big], ignore_index=True), "2011-02-01").set_index("CustomerID")
    assert snap.loc[2, "spend_365"] == 6.0  # only the real GBP 6 purchase
    assert snap.loc[2, "orders_365"] == 2 and snap.loc[2, "cancel_share_365"] == pytest.approx(1 / 3)
