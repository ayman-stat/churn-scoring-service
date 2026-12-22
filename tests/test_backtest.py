from churnsvc.backtest import run


def test_backtest_runs_and_policies_share_the_first_model(snaps):
    r = run(snaps, "2011-05-01", "2011-07-01")
    assert set(r["policy"]) == {"frozen", "monthly retrain", "retrain on trigger"}
    first = r[r["month"] == r["month"].min()]
    assert first["auc"].nunique() == 1  # same model on day one
    frozen = r[r["policy"] == "frozen"]
    assert frozen["model_from"].nunique() == 1
    trig = r[r["policy"] == "retrain on trigger"]
    assert set(trig["action"]) <= {"first deploy", "none", "investigate", "retrain"}
