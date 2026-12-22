"""Load and clean the UCI Online Retail II transactions.

Source: Chen, D. (2019). Online Retail II. UCI Machine Learning Repository,
https://doi.org/10.24432/C5CG6D (CC BY 4.0). One UK online gift retailer,
order lines from 1 Dec 2009 to 9 Dec 2011. Many customers are wholesalers.

The cleaning rules below come out of notebooks/01_eda.ipynb; each one is
explained there with the number of lines it removes.
"""

from __future__ import annotations

import os
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
_REPO = Path(__file__).resolve().parents[2]
# Repo checkout: <repo>/.data. Installed package: ./.data in the working directory.
DATA_DIR = Path(
    os.environ.get("CHURNSVC_DATA")
    or (_REPO / ".data" if (_REPO / "pyproject.toml").exists() else Path.cwd() / ".data")
)

# Stock codes that are fees, postage or manual adjustments rather than products.
NON_PRODUCT_CODES = {
    "POST", "DOT", "M", "C2", "BANK CHARGES", "AMAZONFEE", "ADJUST", "ADJUST2",
    "TEST001", "TEST002", "D", "CRUK", "S", "B", "PADS",
}  # fmt: skip


def download(data_dir: Path = DATA_DIR) -> Path:
    """Fetch the workbook from UCI once; return its path."""
    data_dir.mkdir(parents=True, exist_ok=True)
    xlsx = data_dir / "online_retail_II.xlsx"
    if not xlsx.exists():
        zpath = data_dir / "online_retail_ii.zip"
        if not zpath.exists():
            urllib.request.urlretrieve(URL, zpath)  # noqa: S310 - fixed public URL
        with zipfile.ZipFile(zpath) as z:
            z.extractall(data_dir)
    return xlsx


def load_raw(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Both workbook sheets as one table, cached as parquet after the first read.

    The sheets overlap on 1-9 Dec 2010; that week is kept from the second
    sheet only, so no order line is counted twice.
    """
    cache = data_dir / "lines_raw.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    xlsx = download(data_dir)
    types = {"Invoice": str, "StockCode": str, "Description": str}
    a = pd.read_excel(xlsx, sheet_name="Year 2009-2010", dtype=types)
    b = pd.read_excel(xlsx, sheet_name="Year 2010-2011", dtype=types)
    df = pd.concat([a[a["InvoiceDate"] < "2010-12-01"], b], ignore_index=True)
    df = df.rename(columns={"Customer ID": "CustomerID"})
    df.to_parquet(cache, index=False)
    return df


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Order lines usable for customer features.

    1. Drop lines without a customer ID: they cannot be linked to anyone.
    2. Drop exact duplicate lines: repeated rows from the export, not repeat purchases.
    3. Drop zero and negative prices: bad-debt adjustments and free samples.
    4. Drop fees, postage and manual adjustments (NON_PRODUCT_CODES, gift vouchers).
    Cancellations (invoice numbers starting with "C") are kept and flagged: their
    negative quantities make spend net of returns, and the share of cancelled
    lines is itself a feature.
    """
    df = raw[raw["CustomerID"].notna()]
    df = df.drop_duplicates()
    df = df[df["Price"] > 0]
    code = df["StockCode"].astype(str).str.upper()
    df = df[~code.isin(NON_PRODUCT_CODES) & ~code.str.startswith("GIFT_")].copy()
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["is_cancel"] = df["Invoice"].astype(str).str.startswith("C")
    df["revenue"] = df["Quantity"] * df["Price"]
    return df.reset_index(drop=True)
