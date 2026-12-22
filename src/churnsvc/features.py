"""Point-in-time customer features and the churn label.

Everything about a snapshot date t is computed from order lines strictly
before t, and the label only from orders on or after t. That one rule is what
keeps the offline numbers honest: the model never sees the future.

Population at t: customers with at least one purchase in the 365 days before t.
Label: churned = no purchase in [t, t + 90 days).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LOOKBACK_DAYS = 365
HORIZON_DAYS = 90
DATA_START = pd.Timestamp("2009-12-01")
DATA_END = pd.Timestamp("2011-12-10")  # exclusive: last order line is 9 Dec 2011

FEATURES = [
    "recency_days",
    "tenure_days",
    "orders_90",
    "orders_365",
    "active_months_365",
    "spend_90",
    "spend_365",
    "spend_prev_90",
    "avg_order_value_365",
    "products_365",
    "cancel_share_365",
    "avg_gap_days",
    "last_gap_days",
    "is_uk",
]

FEATURE_LABELS = {
    "recency_days": "Days since last purchase",
    "tenure_days": "Days since first purchase in the last 12 months",
    "orders_90": "Purchases, last 90 days",
    "orders_365": "Purchases, last 365 days",
    "active_months_365": "Months with a purchase, last 12",
    "spend_90": "Net spend, last 90 days",
    "spend_365": "Net spend, last 365 days",
    "spend_prev_90": "Net spend, 90-180 days ago",
    "avg_order_value_365": "Average purchase value, last 365 days",
    "products_365": "Distinct products, last 365 days",
    "cancel_share_365": "Share of lines cancelled, last 365 days",
    "avg_gap_days": "Average days between purchases",
    "last_gap_days": "Days between the last two purchases",
    "is_uk": "UK customer",
}


# What the model sees: the features plus a flag for one-purchase customers. Country
# carries no signal (notebook 1) and is computed for monitoring only.
MODEL_FEATURES = [*(f for f in FEATURES if f != "is_uk"), "single_purchase"]
# Counts and money are heavy-tailed; the linear model uses them on a signed log scale.
HEAVY_TAILED = [
    "orders_90", "orders_365", "spend_90", "spend_365", "spend_prev_90",
    "avg_order_value_365", "products_365", "avg_gap_days", "last_gap_days",
]  # fmt: skip


def orders_table(lines: pd.DataFrame) -> pd.DataFrame:
    """One row per purchase (non-cancelled invoice) with its time and value."""
    sales = lines[~lines["is_cancel"]]
    return (
        sales.groupby(["CustomerID", "Invoice"], as_index=False)
        .agg(t=("InvoiceDate", "min"), value=("revenue", "sum"))
        .sort_values(["CustomerID", "t"], ignore_index=True)
    )


def latest_label_date(horizon_days: int = HORIZON_DAYS) -> pd.Timestamp:
    """Last snapshot whose 90-day outcome is fully observed in the data."""
    return DATA_END - pd.Timedelta(days=horizon_days)


def build_snapshot(lines: pd.DataFrame, as_of: str | pd.Timestamp, with_label: bool = True) -> pd.DataFrame:
    """Features (and optionally the label) for every active customer at `as_of`."""
    t = pd.Timestamp(as_of)
    if t - pd.Timedelta(days=LOOKBACK_DAYS) < DATA_START:
        raise ValueError(f"{t.date()}: needs {LOOKBACK_DAYS} days of history before it")
    past = lines[lines["InvoiceDate"] < t]
    orders = orders_table(past)
    start = t - pd.Timedelta(days=LOOKBACK_DAYS)
    win = orders[orders["t"] >= start]
    if win.empty:
        raise ValueError(f"no active customers at {t.date()}")

    days_ago = (t - win["t"]).dt.total_seconds() / 86400
    g = win.assign(days_ago=days_ago).groupby("CustomerID")
    feat = pd.DataFrame(
        {
            "recency_days": g["days_ago"].min(),
            "orders_90": g["days_ago"].apply(lambda d: int((d < 90).sum())),
            "orders_365": g.size(),
            "active_months_365": g["t"].apply(lambda s: s.dt.to_period("M").nunique()),
        }
    )

    # Spend is net of cancellations, floored at zero. Counting purchases only would let
    # an order cancelled minutes later read as real spend (one customer in this data
    # ordered GBP 77K of a single product and cancelled it). Netting is done in three
    # disjoint periods, each floored at zero, so a cancellation of an older order can
    # never push the 365-day total below the 90-day one.
    lw = past[(past["InvoiceDate"] >= start) & past["CustomerID"].isin(feat.index)]
    line_days = (t - lw["InvoiceDate"]).dt.total_seconds() / 86400

    def net_spend(mask) -> pd.Series:
        s = lw[mask].groupby("CustomerID")["revenue"].sum().clip(lower=0)
        return s.reindex(feat.index, fill_value=0.0)

    feat["spend_90"] = net_spend(line_days < 90)
    feat["spend_prev_90"] = net_spend((line_days >= 90) & (line_days < 180))
    feat["spend_365"] = feat["spend_90"] + feat["spend_prev_90"] + net_spend(line_days >= 180)
    feat["avg_order_value_365"] = feat["spend_365"] / feat["orders_365"]

    gaps = win.groupby("CustomerID")["t"].diff().dt.total_seconds() / 86400
    feat["avg_gap_days"] = gaps.groupby(win["CustomerID"]).mean()
    feat["last_gap_days"] = gaps.groupby(win["CustomerID"]).last()

    # Tenure is measured inside the 365-day window ("days since the first purchase
    # in the last 12 months"). Measuring it from the first purchase in the data
    # would drift by construction: the data starts in Dec 2009, so the later the
    # snapshot, the longer the history anyone can show (see notebooks/01_eda.ipynb).
    feat["tenure_days"] = (t - g["t"].min()).dt.total_seconds() / 86400

    lg = lw.groupby("CustomerID")
    feat["products_365"] = lw[~lw["is_cancel"]].groupby("CustomerID")["StockCode"].nunique()
    feat["cancel_share_365"] = lg["is_cancel"].mean()
    country = lw.groupby("CustomerID")["Country"].agg(lambda s: s.mode().iat[0])
    feat["is_uk"] = (country == "United Kingdom").astype(int)
    feat[["products_365", "cancel_share_365"]] = feat[["products_365", "cancel_share_365"]].fillna(0)

    feat = feat[FEATURES].astype(float)
    feat.insert(0, "as_of", t)
    feat = feat.reset_index()

    if with_label:
        end = t + pd.Timedelta(days=HORIZON_DAYS)
        if end > DATA_END:
            raise ValueError(f"{t.date()}: label not observed until {end.date()}")
        future = lines[(lines["InvoiceDate"] >= t) & (lines["InvoiceDate"] < end) & ~lines["is_cancel"]]
        feat["churned"] = (~feat["CustomerID"].isin(set(future["CustomerID"]))).astype(int)
    return feat


def monthly_snapshots(
    lines: pd.DataFrame, first: str = "2010-12-01", last: str | None = None, with_label: bool = True
) -> pd.DataFrame:
    """Stack snapshots on the first of each month."""
    last_ts = pd.Timestamp(last) if last else latest_label_date().to_period("M").to_timestamp()
    dates = pd.date_range(first, last_ts, freq="MS")
    return pd.concat([build_snapshot(lines, d, with_label) for d in dates], ignore_index=True)


def add_missing_flags(x: pd.DataFrame) -> pd.DataFrame:
    """Gap features are undefined for one-purchase customers; keep that as information."""
    out = x.copy()
    out["single_purchase"] = out["avg_gap_days"].isna().astype(float)
    return out


def check_features(x: pd.DataFrame) -> list[str]:
    """Cheap sanity checks run before training and before scoring."""
    problems = []
    missing = [c for c in FEATURES if c not in x.columns]
    if missing:
        problems.append(f"missing columns: {missing}")
        return problems
    num = x[FEATURES]
    if (num.drop(columns=["avg_gap_days", "last_gap_days"]).isna()).any().any():
        problems.append("unexpected missing values")
    if (num[["recency_days", "tenure_days", "orders_365"]] < 0).any().any():
        problems.append("negative counts or durations")
    if (num["recency_days"] > LOOKBACK_DAYS).any():
        problems.append("recency beyond the lookback window")
    if not np.isfinite(num.fillna(0).to_numpy()).all():
        problems.append("non-finite values")
    if (num["orders_90"] > num["orders_365"]).any() or (num["spend_90"] > num["spend_365"] + 1e-6).any():
        problems.append("90-day values above 365-day values")
    return problems
