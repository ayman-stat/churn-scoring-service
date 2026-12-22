# %% [markdown]
# # 2. Modelling: baselines first, then a choice made before seeing the test set
#
# Built on the decisions from notebook 1: out-of-time evaluation only, training limited to labels that have
# matured by the deploy date, recalibration on the newest matured snapshot.
#
# **Plan, fixed before any test result was looked at**
#
# - *Selection folds* (used to compare and tune): deploy on 1 Mar, 1 Apr and 1 May 2011. Each fold trains on the
#   snapshots matured by then and is scored on the snapshot of its deploy date.
# - *Test* (untouched until the choice was made): deploy on 1 Jun 2011 and score the Jun, Jul, Aug and Sep
#   snapshots with that one frozen model. This also shows how fast the model ages.
# - *Candidates*: a recency rule (what a CRM team does without a model), logistic regression on log-transformed
#   features, and gradient-boosted trees.
# - *Rule*: ship the gradient-boosted model only if it beats logistic regression by at least 0.01 AUC on the
#   selection folds. Below that, the simpler model wins: it is easier to explain, cheaper to serve and monitor,
#   and its whole scoring function fits in a small JSON file.

# %%
import itertools
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from churnsvc.data import clean, load_raw
from churnsvc.features import FEATURE_LABELS, monthly_snapshots
from churnsvc.model import (
    RecencyRule,
    bootstrap_auc,
    bootstrap_auc_diff,
    design_matrix,
    fit_for_deploy,
    make_gbm,
    make_logistic,
    score_metrics,
)

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 140)
NAVY, TEAL, ORANGE, GREY = "#1f3a5f", "#2a9d8f", "#e76f51", "#8d99ae"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11})
IMG = "../docs/img/"
LABELS = {**FEATURE_LABELS, "single_purchase": "Bought only once"}

snaps = monthly_snapshots(clean(load_raw()))
SELECTION = ["2011-03-01", "2011-04-01", "2011-05-01"]
TEST_DEPLOY, TEST_MONTHS = "2011-06-01", ["2011-06-01", "2011-07-01", "2011-08-01", "2011-09-01"]

# %% [markdown]
# ## 2.1 Selection folds

# %%
def fold_auc(estimator, calibrate=False):
    out = []
    for d in SELECTION:
        model = fit_for_deploy(estimator, snaps, d, calibrate=calibrate)
        te = snaps[snaps["as_of"] == d]
        out.append(score_metrics(te["churned"], model.predict_proba(design_matrix(te))[:, 1]).auc)
    return out

rows = [("Recency rule", "-", *fold_auc(RecencyRule()))]
for alpha in [1.0, 10.0, 100.0]:
    rows.append(("Logistic regression", f"alpha={alpha:g}", *fold_auc(make_logistic(alpha))))
for lr, leaves, min_leaf in itertools.product([0.03, 0.1], [7, 15, 31], [50, 200]):
    est = make_gbm(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=min_leaf, max_iter=200)
    rows.append(("Gradient boosting", f"lr={lr}, leaves={leaves}, min_leaf={min_leaf}", *fold_auc(est)))
sel = pd.DataFrame(rows, columns=["model", "settings", *[f"AUC {d[:7]}" for d in SELECTION]])
sel["mean AUC"] = sel.filter(like="AUC 20").mean(axis=1)
sel.sort_values("mean AUC", ascending=False).style.format(precision=3).hide(axis="index")

# %%
best = sel.loc[sel.groupby("model")["mean AUC"].idxmax()].set_index("model")["mean AUC"]
gap = best["Gradient boosting"] - best["Logistic regression"]
print(best.round(4).to_string())
print(f"\nBest boosting minus best logistic: {gap:+.4f} AUC (threshold to ship boosting: +0.010)")
print("Decision:", "gradient boosting" if gap >= 0.01 else "logistic regression")

# %% [markdown]
# - **Both models beat the no-model rule by 0.05 to 0.07 AUC on every fold.** That is the value the model adds.
# - **Boosting adds about 0.004 AUC**, and only with small trees (7 leaves) and a slow learning rate; bigger
#   trees do worse. The signal is close to additive and monotone, which is exactly what the EDA suggested.
# - The regularisation strength of the logistic model hardly matters (alpha from 1 to 100 moves the mean AUC by
#   about 0.001), so alpha 10 is kept rather than chasing the third decimal.
#
# **By the rule set in advance, logistic regression ships.** Boosting stays in the test below as a challenger, so
# the cost of that choice is measured rather than assumed.

# %% [markdown]
# ## 2.2 The untouched test: one model, four months

# %%
models = {
    "Recency rule": fit_for_deploy(RecencyRule(), snaps, TEST_DEPLOY, calibrate=False),
    "Logistic (shipped)": fit_for_deploy(make_logistic(10.0), snaps, TEST_DEPLOY),
    "Boosting (challenger)": fit_for_deploy(
        make_gbm(learning_rate=0.03, max_leaf_nodes=7, min_samples_leaf=200, max_iter=200), snaps, TEST_DEPLOY
    ),
}
rows, preds = [], {}
for month in TEST_MONTHS:
    te = snaps[snaps["as_of"] == month]
    X, y = design_matrix(te), te["churned"].to_numpy()
    for name, m in models.items():
        p = m.predict_proba(X)[:, 1]
        preds[(month, name)] = (y, p)
        sc = score_metrics(y, p)
        lo, hi = bootstrap_auc(y, p, n_boot=500)
        rows.append({
            "month": month[:7], "model": name, "customers": len(y), "churn rate": sc.churn_rate,
            "AUC": sc.auc, "AUC 95% CI": f"{lo:.3f}-{hi:.3f}", "PR AUC": sc.pr_auc,
            "Brier": sc.brier if name != "Recency rule" else np.nan,
            "mean predicted / actual": sc.calibration_ratio if name != "Recency rule" else np.nan,
            "churn in top 10%": sc.top_decile_churn, "churners in top 30%": sc.capture_top30,
        })
test = pd.DataFrame(rows)
test.style.format({"churn rate": "{:.1%}", "AUC": "{:.3f}", "PR AUC": "{:.3f}", "Brier": "{:.3f}",
                   "mean predicted / actual": "{:.2f}", "churn in top 10%": "{:.1%}",
                   "churners in top 30%": "{:.1%}"}, na_rep="-").hide(axis="index")

# %%
rows = []
for month in TEST_MONTHS:
    y, p_log = preds[(month, "Logistic (shipped)")]
    _, p_rec = preds[(month, "Recency rule")]
    _, p_gbm = preds[(month, "Boosting (challenger)")]
    d1 = bootstrap_auc_diff(y, p_log, p_rec, n_boot=500)
    d2 = bootstrap_auc_diff(y, p_gbm, p_log, n_boot=500)
    rows.append({"month": month[:7], "logistic vs recency rule": f"{d1[0]:+.3f} ({d1[1]:+.3f} to {d1[2]:+.3f})",
                 "boosting vs logistic": f"{d2[0]:+.3f} ({d2[1]:+.3f} to {d2[2]:+.3f})"})
pd.DataFrame(rows).set_index("month")

# %% [markdown]
# Paired bootstrap differences on the same customers, with 95% intervals.
#
# - **The model earns its place.** Against the recency rule it adds 0.05-0.06 AUC in every month, an interval
#   well clear of zero. In the riskiest 10% of customers, about 88-91% churn in the first three months.
# - **The cost of choosing the simpler model is small and now measured.** Boosting is ahead by 0.002-0.004 AUC,
#   and every interval touches or crosses zero. If there is a gain it is minor; it is the first thing to revisit
#   with more history.
# - **The model ages through calibration, not ranking.** AUC holds near 0.80 for three months and dips in September.
#   The predicted churn rate, though, runs 12% high in August and 27% high in September: the autumn peak lowers the
#   true churn rate, and a model calibrated in spring cannot know that. This is the main operational risk, and it
#   shapes the monitoring in notebook 3.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for month, colour in zip(TEST_MONTHS, [NAVY, TEAL, ORANGE, GREY], strict=True):
    y, p = preds[(month, "Logistic (shipped)")]
    frac, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    ax[0].plot(mean_pred, frac, marker="o", ms=3, color=colour, label=month[:7])
ax[0].plot([0, 1], [0, 1], ls="--", color="lightgrey")
ax[0].set(title="Calibration of the June model by month", xlabel="Predicted churn probability",
          ylabel="Observed churn rate")
ax[0].legend(frameon=False)
y, p = preds[("2011-06-01", "Logistic (shipped)")]
order = np.argsort(-p)
deciles = np.array_split(y[order], 10)
ax[1].bar(range(1, 11), [d.mean() for d in deciles], color=NAVY)
ax[1].axhline(y.mean(), color=ORANGE, ls="--", label=f"average {y.mean():.0%}")
ax[1].set(title="Churn rate by risk decile, June 2011", xlabel="Risk decile (1 = riskiest)", ylabel="Churn rate")
ax[1].legend(frameon=False)
fig.tight_layout()
fig.savefig(IMG + "model-calibration-deciles.png", bbox_inches="tight")

# %% [markdown]
# ## 2.3 What drives the score
#
# Two views, because the features are strongly correlated (notebook 1) and each view alone can mislead.

# %%
art_model = models["Logistic (shipped)"]
base = art_model.calibrated_classifiers_[0].estimator.estimator
names = base.named_steps["prep"].get_feature_names_out()
coef = pd.Series(base.named_steps["clf"].coef_[0], index=[n.split("__", 1)[1] for n in names])
coef_table = coef.rename(LABELS).sort_values(key=np.abs, ascending=False).to_frame("log-odds per 1 SD")

te = snaps[snaps["as_of"] == "2011-06-01"]
X, y = design_matrix(te), te["churned"]
groups = {
    "Purchase frequency (orders, active months)": ["orders_90", "orders_365", "active_months_365"],
    "Spend (90 days, 365 days, prior 90, basket)": ["spend_90", "spend_365", "spend_prev_90", "avg_order_value_365"],
    "Recency": ["recency_days"],
    "Gaps between purchases": ["avg_gap_days", "last_gap_days", "single_purchase"],
    "Breadth and returns (products, cancellations)": ["products_365", "cancel_share_365"],
    "Tenure in the last 12 months": ["tenure_days"],
}
rng = np.random.default_rng(0)
base_auc = score_metrics(y, art_model.predict_proba(X)[:, 1]).auc
drops = {}
for g, cols in groups.items():
    vals = []
    for _ in range(20):
        Xp = X.copy()
        idx = rng.permutation(len(Xp))
        Xp[cols] = Xp[cols].to_numpy()[idx]
        vals.append(base_auc - score_metrics(y, art_model.predict_proba(Xp)[:, 1]).auc)
    drops[g] = (np.mean(vals), np.std(vals))
imp = pd.DataFrame(drops, index=["AUC lost when shuffled", "sd"]).T.sort_values("AUC lost when shuffled")

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.barh(imp.index, imp["AUC lost when shuffled"], xerr=imp["sd"], color=TEAL)
ax.set(title="Grouped permutation importance, June 2011 test", xlabel="AUC lost when the group is shuffled together")
fig.tight_layout()
fig.savefig(IMG + "model-importance.png", bbox_inches="tight")
coef_table.style.format("{:+.2f}")

# %% [markdown]
# - **How often a customer buys is the score.** Shuffling the purchase-frequency group costs about 0.23 AUC, the
#   model's AUC falls from 0.80 to about 0.57. Spend comes a distant second (about 0.01).
# - **Recency looks weak here only because it is redundant.** Shuffling it alone costs about 0.003 AUC: purchases in
#   the last 90 days already carry most of what recency says (Spearman -0.87, notebook 1). Gaps between purchases,
#   tenure, breadth and cancellations add nothing measurable once frequency is in the model.
# - **Single coefficients should not be read alone.** Net spend in the last 90 days has a *positive* coefficient,
#   which looks like "spending more raises churn risk". It is a conditional effect: purchases and spend in the last
#   90 days are correlated at 0.95, so the coefficient describes spend *at a fixed number of purchases*, i.e.
#   bigger baskets per order. One plausible reading is bulk buyers who restock less often, but the data cannot
#   confirm it. The grouped importance above is
#   the honest summary; individual signs are not causal and are not shown to business users.
# - **Country is not a model input.** The EDA found no signal in it (AUC 0.51); it is computed and monitored only.
#
# Per-customer reasons in the API follow the same logic. Contributions to the log-odds, relative to an average
# customer, are summed within the groups above; a group counts only if it adds at least 0.1. It is then named by
# its input that raises risk the most *in the direction that raises churn on its own* ("Months with a purchase,
# last 12: low"), so a conditional sign like the one on 90-day spend is never shown. Reasons describe the model,
# not causes.

# %% [markdown]
# ## 2.4 Where the model is wrong

# %%
te = snaps[snaps["as_of"] == "2011-06-01"].copy()
te["p"] = art_model.predict_proba(design_matrix(te))[:, 1]
te["error"] = np.select(
    [(te["p"] >= 0.5) & (te["churned"] == 0), (te["p"] < 0.5) & (te["churned"] == 1)],
    ["false alarm", "missed churner"], default="correct")
cols = ["recency_days", "orders_365", "active_months_365", "spend_365", "avg_gap_days"]
prof = te.groupby("error")[cols].median().rename(columns=LABELS)
prof.insert(0, "customers", te["error"].value_counts())
prof.style.format(precision=0)

# %% [markdown]
# - **False alarms** look like the churners they sit beside: few purchases, a long gap since the last one. Their
#   behaviour is genuinely ambiguous, and with purchase history alone there is nothing more to separate them.
#   Since about a fifth of "churners" return within the next quarter anyway (notebook 1), some of these customers
#   are simply slow buyers.
# - **Missed churners** are regular, recent customers who stop without warning. No feature in transaction data
#   predicts that; it would need signals the data does not have (complaints, service issues, a competitor's offer).
#
# These limits belong in the model card: the score is good at ranking lapsing customers, and blind to sudden
# defections by active ones.

# %% [markdown]
# ## 2.5 Decision
#
# | Question | Answer |
# |---|---|
# | Does a model beat the no-model rule? | Yes: +0.05 AUC in every test month, intervals clear of zero |
# | Which model? | Calibrated logistic regression, by the rule fixed before testing (boosting +0.004 on selection folds, below the 0.01 bar) |
# | Cost of that choice | 0.002-0.004 AUC on the test months, not significant; revisit when more history is available |
# | Main risk in production | Seasonal calibration drift (predicted rate 27% too high by September), not ranking decay |
# | What the model uses | Purchase frequency above all, then spend; the rest is close to redundant |
# | Explanations | Grouped permutation importance for the model; signed contributions for each customer; no causal claims |
