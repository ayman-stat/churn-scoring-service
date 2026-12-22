"""Synthetic order lines with a known structure, so tests need no download.

Each customer buys on a fairly regular cycle of their own length until a lapse
date, then stops; frequent buyers stay longer. This gives enough signal to
train and check every part of the pipeline. Unlike the real data, recency alone
is almost as good as the model here, so the fixtures train with the "beat the
recency rule" gate switched off, and tests/test_train.py checks that the gate
then refuses to ship.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

START, END = pd.Timestamp("2009-12-01"), pd.Timestamp("2011-12-09")


def make_lines(n_customers: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    span = (END - START).days
    rows = []
    inv = 100000
    for cid in range(10000, 10000 + n_customers):
        cycle = rng.lognormal(np.log(30), 0.8)  # typical days between purchases
        first = rng.uniform(0, span * 0.8)
        lapse = first + rng.exponential(6000 / cycle)  # frequent buyers stay longer
        country = "United Kingdom" if rng.random() < 0.9 else "France"
        t = first
        while t < min(lapse, span):
            inv += 1
            when = START + pd.Timedelta(days=float(t))
            for _ in range(rng.integers(1, 4)):
                code = f"P{rng.integers(1, 50):03d}"
                qty, price = int(rng.integers(1, 24)), float(rng.choice([0.85, 1.25, 2.95, 4.95]))
                rows.append((str(inv), code, qty, when, price, cid, country))
            if rng.random() < 0.05:  # a later partial cancellation
                rows.append((f"C{inv}", code, -1, when + pd.Timedelta(days=2), price, cid, country))
            t += rng.gamma(4.0, cycle / 4.0)
    df = pd.DataFrame(
        rows, columns=["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price", "CustomerID", "Country"]
    )
    df["is_cancel"] = df["Invoice"].str.startswith("C")
    df["revenue"] = df["Quantity"] * df["Price"]
    return df.sort_values("InvoiceDate", ignore_index=True)


@pytest.fixture(scope="session")
def lines() -> pd.DataFrame:
    return make_lines()


@pytest.fixture(scope="session")
def snaps(lines) -> pd.DataFrame:
    from churnsvc.features import monthly_snapshots

    return monthly_snapshots(lines, first="2010-12-01", last="2011-08-01")


@pytest.fixture(scope="session")
def artifact(snaps, tmp_path_factory):
    from churnsvc.train import train

    out = tmp_path_factory.mktemp("models")
    art, path = train(
        snaps,
        "2011-06-01",
        out_dir=out,
        tracking_uri=f"sqlite:///{out / 'mlflow.db'}",
        register=False,
        min_lift=-1.0,
    )
    return art, path
