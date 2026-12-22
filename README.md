# churn-scoring-service

A churn model run the way a production team would run it: point-in-time features, training that only uses
outcomes already known on the deploy date, a model shipped as a small JSON file behind a FastAPI service,
tracked in MLflow, monitored for drift, and a retraining rule tested by replaying six months of operations.

Data: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), two years of orders
from a UK online wholesaler (CC BY 4.0).

## Results

Scored on months the model never saw, deployed on 1 June 2011 and left untouched:

| | Jun | Jul | Aug | Sep |
|---|---|---|---|---|
| Recency rule (no model) AUC | 0.746 | 0.746 | 0.734 | 0.708 |
| **Logistic regression (shipped) AUC** | **0.798** | **0.801** | **0.791** | **0.769** |
| Gradient boosting (challenger) AUC | 0.801 | 0.805 | 0.795 | 0.771 |
| Shipped model: churn in riskiest 10% | 90.7% | 91.0% | 88.2% | 81.0% |
| Shipped model: mean predicted / actual | 1.02 | 1.05 | 1.12 | 1.27 |

- The model beats the no-model rule by 0.05-0.06 AUC every month (paired bootstrap, intervals clear of zero).
- Boosting was 0.004 AUC better on the selection folds, below the 0.01 bar set before testing, so the simpler
  model ships. On the test months the gap is 0.002-0.004, with every interval touching or crossing zero.
- Ranking holds for three months; **calibration is what decays**, as the autumn peak lowers churn. Replaying
  April to September, monthly retraining cuts the Brier score from 0.194 to 0.184 while AUC barely moves.

![Calibration and risk deciles](docs/img/model-calibration-deciles.png)

## Read it in this order

1. [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb): data quality, cleaning decisions, how churn is defined
   and why 90 days, label noise, snapshot design, and two drift traps found before modelling.
2. [`notebooks/02_modelling.ipynb`](notebooks/02_modelling.ipynb): baselines, time-ordered model selection,
   the untouched test, what drives the score, where it is wrong.
3. [`notebooks/03_monitoring.ipynb`](notebooks/03_monitoring.ipynb): the retraining policies replayed month
   by month, and what the drift alerts did and did not catch.
4. [`docs/model_card.md`](docs/model_card.md): the one-page summary, limits included.

## Design decisions

| Decision | Why |
|---|---|
| Features at date t use only lines before t; the label only lines from t on | No leakage; checked by a test that adds future orders and expects identical features |
| Spend is net of cancellations | An order cancelled minutes later is not spend; a regression test covers the £77K case found in review |
| A model deployed on T trains on snapshots up to T - 90 days | Later outcomes do not exist yet on T; random or in-time splits would overstate accuracy |
| Recalibrate on the newest matured snapshot | Churn moves with the season; the most recent base rate is the best guess for the next one |
| Tenure measured inside the 12-month window | Tenure from first-ever purchase grows with the age of the data and drifts by construction |
| Logistic regression over boosting | Rule fixed in advance; the measured cost is 0.002-0.004 AUC, not significant |
| Model shipped as JSON, not a pickle | Readable in review, safe to load, no scikit-learn in the serving image; a test checks it reproduces scikit-learn to 1e-10 |
| Drift says "investigate", matured outcomes say "retrain" | In the replay, input drift fired in months when the ranking was fine, and missed the calibration problem |

## How it runs

```text
monthly, on the 1st
  churnsvc data        clean orders, build snapshots
  churnsvc train       fit on matured snapshots, calibrate, quality gate, export JSON, log + register in MLflow
  churnsvc score       score every active customer -> scores.csv (probability, percentile, band, reasons)
  churnsvc monitor     PSI of inputs and score; matured AUC and calibration 90 days on -> action + reasons
on demand
  POST /score          the same model behind FastAPI, for CRM lookups
```

## Quickstart

```bash
python -m venv .venv && . .venv/bin/activate     # Python 3.12+; Windows: .venv\Scripts\activate
pip install -e ".[serve,train,dev]"
pytest -q                                        # 49 tests on synthetic orders, no download needed

churnsvc data                                    # downloads ~45 MB from UCI on first run
churnsvc train --deploy-date 2011-09-01          # writes models/2011-09-01/model.json and models/current/
churnsvc score --as-of 2011-09-01
churnsvc monitor --as-of 2011-09-01
churnsvc backtest
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Serve it:

```bash
uvicorn churnsvc.api:app --port 8000
# or
docker build -t churnsvc . && docker run -p 8000:8000 churnsvc

curl -X POST localhost:8000/score -H "Content-Type: application/json" --data @examples/request.json
```

```json
{
  "model_version": "2011-09-01",
  "scores": [
    {
      "customer_id": "12346",
      "churn_probability": 0.9579,
      "risk_percentile": 99.9,
      "risk_band": "top 20%",
      "top_reasons": ["Net spend, last 365 days: low", "Months with a purchase, last 12: low"]
    },
    {
      "customer_id": "12348",
      "churn_probability": 0.5652,
      "risk_percentile": 34.0,
      "risk_band": "lower 50%",
      "top_reasons": []
    }
  ]
}
```

Customer 12346 placed one £77K order and cancelled it 16 minutes later; net spend is zero, so the score is
high. Risk bands are ranks against the training population: more than half of active customers lapse in any
90 days here, so a "lower 50%" customer like 12348 can still have a 57% churn probability. Reasons list the
inputs that raise a customer's risk above average, at most two, and only when the effect is material and
points the intuitive way; below-average customers usually get none. (Two of the three example customers shown.)

## Layout

```text
src/churnsvc/
  data.py        download, load, clean (each rule documented)
  features.py    point-in-time snapshot builder and checks
  model.py       candidates, training window rule, metrics, bootstrap
  artifact.py    the JSON model: scoring, reasons, export from scikit-learn
  train.py       monthly training job, quality gate, MLflow tracking
  mlflow_model.py  pyfunc wrapper for the MLflow registry
  score.py       batch scoring, bands, reasons
  api.py         FastAPI service with input validation
  monitor.py     PSI, reference profiles, the action rule
  backtest.py    month-by-month replay of retraining policies
  cli.py         the commands above
tests/           synthetic-data tests: leakage, label maturity, artifact parity, API contract, monitoring
models/current/  the deployed model (JSON, 75 KB)
```

## Limits

Two years of one company's orders. The model cannot see sudden defections by active customers, over-predicts
churn before the autumn peak, and scores registered customers only. Details in the
[model card](docs/model_card.md).
