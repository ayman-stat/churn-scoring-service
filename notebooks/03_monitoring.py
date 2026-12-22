# %% [markdown]
# # 3. Monitoring and retraining: six months of operations, replayed
#
# Notebook 2 showed that a frozen model keeps its ranking for about three months but its probabilities drift with
# the season. This notebook replays April to September 2011 month by month, exactly as the service would run, and
# compares three policies:
#
# - **Frozen**: deploy on 1 April, never touch it.
# - **Monthly retrain**: refit and recalibrate on the first of every month on whatever labels have matured.
# - **Retrain on trigger**: keep the model until monitoring finds evidence it got worse.
#
# Each policy only sees what would have been known on the day: training labels at least 90 days old, input drift
# on the day, and the deployed model's own outcomes once they mature (90 days after it scored a snapshot).
#
# One caveat on the comparison: the frozen model is deployed early, when only two snapshots have matured (fit on
# December 2010, calibrated on January 2011). Part of what retraining gains below is simply more training data,
# not only fresher data. That is the real situation of a model launched early, but it flatters retraining.

# %%
import warnings

import matplotlib.pyplot as plt
import pandas as pd

from churnsvc.backtest import _fit, run
from churnsvc.data import clean, load_raw
from churnsvc.features import FEATURE_LABELS, monthly_snapshots
from churnsvc.monitor import Thresholds, drift

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 160, "display.max_colwidth", 90)
NAVY, TEAL, ORANGE, GREY = "#1f3a5f", "#2a9d8f", "#e76f51", "#8d99ae"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11})
IMG = "../docs/img/"
snaps = monthly_snapshots(clean(load_raw()))

# %% [markdown]
# ## 3.1 The rule
#
# Monitoring has two speeds, so the rule has two levels:
#
# | Signal | Available | Threshold | Action |
# |---|---|---|---|
# | Score PSI against the training reference | on the scoring day | 0.25 | investigate |
# | Any feature PSI against the training reference | on the scoring day | 0.25 | investigate |
# | Matured AUC drop against the AUC at training time | 90 days later | 0.03 | retrain |
# | Matured mean predicted / actual churn | 90 days later | outside 0.90-1.10 | retrain |
#
# Drift only raises "investigate": a shift in inputs is a reason to look, not proof the model is worse. Only
# matured outcomes trigger a retrain. 0.25 is the conventional "large shift" level for PSI; a 0.03 AUC drop is
# larger than the sampling noise of one month (95% intervals of about +/-0.015 in notebook 2); 10% on calibration is where the expected
# number of churners in a retention campaign starts to be visibly wrong.

# %%
Thresholds()

# %% [markdown]
# ## 3.2 The replay

# %%
bt = run(snaps, "2011-04-01", "2011-09-01")
trig = bt[bt["policy"] == "retrain on trigger"][["month", "model_from", "action", "reasons"]]
trig.style.hide(axis="index")

# %%
summary = bt.pivot_table(index="month", columns="policy", values=["auc", "calibration_ratio", "brier"])
summary.style.format(precision=3)

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
colours = {"frozen": GREY, "monthly retrain": NAVY, "retrain on trigger": ORANGE}
for name, g in bt.groupby("policy"):
    ax[0].plot(pd.to_datetime(g["month"]), g["auc"], marker="o", ms=4, color=colours[name], label=name)
    ax[1].plot(pd.to_datetime(g["month"]), g["calibration_ratio"], marker="o", ms=4, color=colours[name], label=name)
ax[0].set(title="Ranking quality (AUC) by month", ylabel="AUC")
ax[1].axhspan(0.9, 1.1, color=TEAL, alpha=0.12, label="tolerance band")
ax[1].axhline(1.0, color="lightgrey", ls="--")
ax[1].set(title="Mean predicted / actual churn by month", ylabel="ratio")
for a in ax:
    a.tick_params(axis="x", rotation=30)
ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(IMG + "monitoring-backtest.png", bbox_inches="tight")

# %%
bt.groupby("policy")[["auc", "brier", "calibration_ratio"]].mean().style.format(precision=3)

# %% [markdown]
# - **Retraining barely changes the ranking.** Average AUC is within 0.002 across the three policies. The same
#   features rank customers the same way across the six months; there is nothing new for a refit to learn.
# - **Retraining fixes the probabilities, once there is recent evidence to fix them with.** In April and May every
#   policy over-predicts by about 15%: the newest matured outcomes are still from winter. From June, monthly
#   recalibration keeps the error within 2-8% through August, while the frozen model drifts to 11-23% and then
#   40%. Over the six months the Brier score falls from 0.194 (frozen) to 0.184 (monthly).
# - **The trigger policy gets almost all of that with one retrain instead of five.** It caught the calibration
#   problem as soon as the April model's outcomes matured (July), and from then on tracks the monthly policy.
# - **No policy handles September.** The retrained models over-predict by about 25%, the frozen one by 40%: the autumn buying season lowers churn
#   faster than any model calibrated on spring and summer outcomes can see. A seasonal adjustment would need the
#   same month a year earlier, and this data has only one year of history before the snapshots start. This is
#   the main open risk and is written into the model card.
#
# **Choice: retrain monthly on a schedule, and keep the triggers as alarms.** A logistic refit takes seconds and
# the backtest shows it never hurts, so a schedule is the simpler operation. The triggers stay because they are
# the only thing that would catch a problem between runs, and "investigate" alerts point a person at the reason.

# %% [markdown]
# ## 3.3 What the drift alerts were about

# %%
art = _fit(snaps, "2011-04-01")
rows = {}
for month in pd.date_range("2011-04-01", "2011-09-01", freq="MS"):
    cur = snaps[snaps["as_of"] == month]
    s_psi, f_psi = drift(art.reference, cur, art.predict_proba(cur))
    rows[month.strftime("%Y-%m")] = {"score": s_psi, **f_psi}
psi_table = pd.DataFrame(rows).rename(index={**FEATURE_LABELS, "score": "Model score"})
psi_table = psi_table.loc[psi_table.max(axis=1).sort_values(ascending=False).index]
psi_table.style.format(precision=2).background_gradient(cmap="Oranges", vmin=0, vmax=0.4)

# %% [markdown]
# PSI of each input against the April model's training data (Dec 2010 to Jan 2011 snapshots).
#
# - **Only the short-window inputs move** (recency, purchases and spend in the last 90 days) plus tenure, and for
#   calendar reasons rather than because customers changed. The training snapshots sit right after the Christmas
#   peak, when most customers had bought recently; spring and summer snapshots have longer recencies and fewer
#   recent orders. Tenure inside the 12-month window grows as the customer base matures. The 12-month inputs
#   that carry most of the model's weight do not move at all.
# - **The model score itself stays stable** (PSI under 0.1), because the inputs that move carry little weight
#   once 12-month purchase frequency is known (notebook 2). This is exactly why drift alone is not a retrain
#   trigger: here it would have fired in most months while the ranking was fine.
# - **What drift did not show** is the calibration problem. Score PSI stayed low while the churn rate fell from
#   62% to 51%. Only matured outcomes revealed it, which is why the rule weights them more.
