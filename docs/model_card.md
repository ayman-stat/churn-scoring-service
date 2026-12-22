# Model card: customer churn score

## What it predicts

The probability that a customer who bought in the last 12 months makes **no purchase in the next 90 days**.
Scores are produced on the first of each month for every active customer.

## Data

UCI Online Retail II: order lines of a UK online gift wholesaler, Dec 2009 to Dec 2011, 5,875 registered
customers after cleaning (CC BY 4.0, doi:10.24432/C5CG6D). Monthly snapshots from Dec 2010 to Sep 2011,
about 4,200-4,300 customers each. Lines without a customer ID (22.5%) cannot be used.

## Model

Logistic regression on 14 inputs (counts and spend on a signed log scale, standardised; country is
monitored but not used), L2 penalty
alpha = 10, then Platt scaling on the newest snapshot whose outcome is known. Gradient-boosted trees were
tested and rejected under a rule fixed in advance (needed +0.01 AUC on the selection folds; delivered
+0.004). The deployed model is a JSON file of 14 coefficients plus scaling and calibration constants.

**Training window rule:** a model deployed on date T learns only from snapshots up to T - 90 days, because
later outcomes do not exist yet on T. The newest of those snapshots is held out of the fit and used for
calibration and the quality gate (AUC at least 0.70 and at least 0.02 above the recency rule on that
snapshot).

## Performance (model deployed 1 Jun 2011, never refit)

| Month scored | Churn rate | AUC (95% CI) | Mean predicted / actual | Churn in riskiest 10% |
|---|---|---|---|---|
| Jun 2011 | 63.4% | 0.798 (0.784-0.813) | 1.02 | 90.7% |
| Jul 2011 | 61.4% | 0.801 (0.788-0.814) | 1.05 | 91.0% |
| Aug 2011 | 56.9% | 0.791 (0.776-0.804) | 1.12 | 88.2% |
| Sep 2011 | 50.5% | 0.769 (0.756-0.782) | 1.27 | 81.0% |

A recency-only rule scores 0.05-0.06 AUC lower in every month (paired bootstrap intervals clear of zero).

## What drives it

Purchase frequency over the last 12 months and the last 90 days, by a wide margin (shuffling it costs 0.23
AUC), then spend (0.01). Recency adds little once recent purchase counts are known. Single coefficients
are conditional on correlated inputs and are not causal. Per-customer reasons in the API come from input
groups (purchase frequency, spend, recency, gaps, tenure, range and returns) that add at least 0.1 to the
customer's log-odds compared with an average customer, each named by an input pointing the way that raises
churn on its own.

## Known limits

- **Seasonal calibration.** Before the autumn peak the model over-predicts churn: by 25% in September 2011
  even with monthly retraining. Treat probabilities as likely too high from August on; October and November
  were not evaluated (their outcomes fall after the data ends). A fix needs a second year of history to
  calibrate against the same month a year earlier.
- **Sudden defections are invisible.** Missed churners are recent, regular buyers who stop without warning;
  transaction history holds no signal for them.
- **The label is noisy.** 18-22% of customers labelled churned (development snapshots) buy again in the following quarter. "Churned"
  means "lapsed for 90 days", not "gone for good".
- **Fully cancelled orders still count as purchases** in the purchase counts (their spend nets to zero).
- **Registered customers only.** Guest checkouts have no ID and no score.
- **One business, two years.** Nothing here has been validated on another company's customers.

## Intended use

Ranking active customers for a retention contact list, and estimating how many will lapse. Not for pricing,
credit or any decision about an individual that the individual cannot see or contest.

## Operations

Retrain on the first of every month (seconds on a laptop). Monitoring compares inputs and scores with the
training reference (PSI) and, 90 days later, checks the model's matured AUC and calibration. Input drift
raises "investigate"; a matured AUC drop above 0.03 or calibration outside 0.90-1.10 raises "retrain".
See notebooks/03_monitoring.ipynb for the six-month replay behind these choices.
