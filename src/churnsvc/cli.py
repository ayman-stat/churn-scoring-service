"""Command line: the same steps a scheduler would run each month.

churnsvc data                                 download, clean, build snapshots
churnsvc train --deploy-date 2011-09-01       fit, gate, export JSON, log to MLflow
churnsvc score --as-of 2011-09-01             score every active customer
churnsvc monitor --as-of 2011-09-01           drift, matured performance, action
churnsvc backtest                             compare retraining policies
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from churnsvc.artifact import LogisticArtifact
from churnsvc.data import DATA_DIR, clean, load_raw
from churnsvc.features import HORIZON_DAYS, build_snapshot, monthly_snapshots
from churnsvc.model import score_metrics
from churnsvc.monitor import decide, drift


def _lines() -> pd.DataFrame:
    cache = DATA_DIR / "lines_clean.parquet"
    if not cache.exists():
        clean(load_raw()).to_parquet(cache, index=False)
    return pd.read_parquet(cache)


def _snapshots() -> pd.DataFrame:
    cache = DATA_DIR / "snapshots.parquet"
    if not cache.exists():
        monthly_snapshots(_lines()).to_parquet(cache, index=False)
    return pd.read_parquet(cache)


def cmd_data(args) -> None:
    s = _snapshots()
    print(f"{len(s):,} customer-months, {s['as_of'].nunique()} snapshots -> {DATA_DIR}")


def cmd_train(args) -> None:
    from churnsvc.train import train

    art, path = train(_snapshots(), args.deploy_date, args.out, register=not args.no_register)
    current = Path(args.out) / "current" / "model.json"
    current.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, current)
    print(json.dumps(art.metadata, indent=2))
    print(f"saved {path} and {current}")


def cmd_score(args) -> None:
    from churnsvc.score import score_frame

    art = LogisticArtifact.load(args.model)
    x = build_snapshot(_lines(), args.as_of, with_label=False)
    out = score_frame(art, x)
    out.to_csv(args.out, index=False)
    print(out["risk_band"].value_counts().to_string())
    print(f"{len(out):,} customers scored -> {args.out}")


def cmd_monitor(args) -> None:
    art = LogisticArtifact.load(args.model)
    lines = _lines()
    t = pd.Timestamp(args.as_of)
    x = build_snapshot(lines, t, with_label=False)
    s_psi, f_psi = drift(art.reference, x, art.predict_proba(x))
    matured_auc = matured_cal = None
    lag = (t - pd.Timedelta(days=HORIZON_DAYS)).to_period("M").to_timestamp()
    if lag >= pd.Timestamp(art.metadata["deploy_date"]):
        lab = build_snapshot(lines, lag)
        m = score_metrics(lab["churned"], art.predict_proba(lab))
        matured_auc, matured_cal = m.auc, m.calibration_ratio
    d = decide(s_psi, f_psi, matured_auc, art.metadata["reference_auc"], matured_cal)
    report = {
        "as_of": str(t.date()),
        "model": art.metadata["deploy_date"],
        "score_psi": round(s_psi, 3),
        "feature_psi": {k: round(v, 3) for k, v in sorted(f_psi.items(), key=lambda kv: -kv[1])},
        "matured_auc": None if matured_auc is None else round(matured_auc, 3),
        "matured_calibration_ratio": None if matured_cal is None else round(matured_cal, 3),
        "action": d.action,
        "reasons": d.reasons,
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def cmd_backtest(args) -> None:
    from churnsvc.backtest import run

    r = run(_snapshots(), args.first, args.last)
    r.to_csv(args.out, index=False)
    print(r.groupby("policy")[["auc", "brier"]].mean().round(4).to_string())


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="churnsvc")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data").set_defaults(fn=cmd_data)
    t = sub.add_parser("train")
    t.add_argument("--deploy-date", required=True)
    t.add_argument("--out", default="models")
    t.add_argument("--no-register", action="store_true")
    t.set_defaults(fn=cmd_train)
    s = sub.add_parser("score")
    s.add_argument("--as-of", required=True)
    s.add_argument("--model", default="models/current/model.json")
    s.add_argument("--out", default="scores.csv")
    s.set_defaults(fn=cmd_score)
    m = sub.add_parser("monitor")
    m.add_argument("--as-of", required=True)
    m.add_argument("--model", default="models/current/model.json")
    m.add_argument("--out", default="monitoring.json")
    m.set_defaults(fn=cmd_monitor)
    b = sub.add_parser("backtest")
    b.add_argument("--first", default="2011-04-01")
    b.add_argument("--last", default="2011-09-01")
    b.add_argument("--out", default="docs/backtest.csv")
    b.set_defaults(fn=cmd_backtest)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
