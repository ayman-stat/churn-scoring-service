# %% [markdown]
# # 1. Exploratory analysis: what the data can and cannot support
#
# Before any model, this notebook answers four questions:
#
# 1. What is in the data, and what is broken in it?
# 2. Who are the customers, and how do they buy?
# 3. What should "churn" mean here, and how noisy is that label?
# 4. Which signals relate to churn, and what does that imply for the model and the service?
#
# Data: UCI Online Retail II (Chen 2019, CC BY 4.0). One UK online gift retailer, every order line from
# 1 Dec 2009 to 9 Dec 2011. Run `churnsvc data` once to download and cache it.
#
# **What this notebook does not look at.** The snapshots from 1 June 2011 on are the test set of notebook 2.
# Everything about outcomes here (churn rates, returns, which signals predict churn) uses only orders before
# 1 June 2011 and the snapshots from December 2010 to May 2011. Sections 1.1 and 1.2 describe the whole file,
# because cleaning rules and customer counts involve no outcomes.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from churnsvc.data import NON_PRODUCT_CODES, clean, load_raw
from churnsvc.features import FEATURE_LABELS, FEATURES, monthly_snapshots, orders_table

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)
NAVY, TEAL, ORANGE, GREY = "#1f3a5f", "#2a9d8f", "#e76f51", "#8d99ae"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11})
IMG = "../docs/img/"
DEV_END = pd.Timestamp("2011-05-01")  # last development snapshot; later ones are the test set

raw = load_raw()
print(f"{len(raw):,} order lines, {raw['InvoiceDate'].min():%d %b %Y} to {raw['InvoiceDate'].max():%d %b %Y}")
raw.head()

# %% [markdown]
# ## 1.1 Data quality
#
# Each problem is counted on the raw table before deciding what to do with it.

# %%
is_cancel = raw["Invoice"].str.startswith("C")
code = raw["StockCode"].astype(str).str.upper()
issues = pd.DataFrame(
    {
        "lines": [
            raw["CustomerID"].isna().sum(),
            raw.duplicated().sum(),
            (raw["Price"] <= 0).sum(),
            (code.isin(NON_PRODUCT_CODES) | code.str.startswith("GIFT_")).sum(),
            is_cancel.sum(),
            ((raw["Quantity"] < 0) & ~is_cancel).sum(),
        ]
    },
    index=[
        "No customer ID",
        "Exact duplicate line",
        "Zero or negative price",
        "Fee, postage or adjustment code",
        "Cancellation (invoice starts with C)",
        "Negative quantity, not a cancellation",
    ],
)
issues["share"] = (issues["lines"] / len(raw)).map("{:.1%}".format)
issues

# %% [markdown]
# What each one means and the decision taken (implemented in `churnsvc.data.clean`):
#
# - **No customer ID (22.5%)**: guest checkouts. They cannot be linked to a customer, so they cannot enter a
#   customer-level model. Dropped. This is the biggest limitation of the data: the model covers registered
#   customers only.
# - **Exact duplicates**: identical rows, same invoice, product, time and price. Treated as export duplicates and dropped.
# - **Zero or negative prices**: bad-debt adjustments and free samples, not purchases. Dropped.
# - **Fees and adjustments**: postage, bank charges, manual adjustments. Not products, dropped.
# - **Cancellations**: kept. Their negative quantities make spend net of returns, and the share of cancelled
#   lines is itself a candidate signal.
# - **Negative quantities that are not cancellations**: all of them have no customer ID (checked below), so
#   rule 1 already removes them.

# %%
neg = raw[(raw["Quantity"] < 0) & ~is_cancel]
print("of those, lines with a customer ID:", int(neg["CustomerID"].notna().sum()))

lines = clean(raw)
funnel = pd.Series(
    {
        "Raw lines": len(raw),
        "With a customer ID": raw["CustomerID"].notna().sum(),
        "After all cleaning rules": len(lines),
    }
)
print(funnel.map("{:,}".format).to_string())
print(f"Customers: {lines['CustomerID'].nunique():,}")

# %% [markdown]
# ## 1.2 Who the customers are

# %%
orders = orders_table(lines)
per_customer = orders.groupby("CustomerID").agg(orders=("Invoice", "size"), spend=("value", "sum"))
country = lines.groupby("CustomerID")["Country"].agg(lambda s: s.mode().iat[0])
summary = pd.Series(
    {
        "Purchases (non-cancelled invoices)": f"{len(orders):,}",
        "Customers": f"{len(per_customer):,}",
        "UK customers": f"{(country == 'United Kingdom').mean():.0%}",
        "Customers with one purchase only": f"{(per_customer['orders'] == 1).mean():.0%}",
        "Median purchases per customer": f"{per_customer['orders'].median():.0f}",
        "Median purchase value": f"£{orders['value'].median():,.0f}",
        "99th percentile purchase value": f"£{orders['value'].quantile(0.99):,.0f}",
        "Largest purchase": f"£{orders['value'].max():,.0f}",
    }
)
summary

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
counts = per_customer["orders"].clip(upper=40)
ax[0].hist(counts, bins=np.arange(1, 42) - 0.5, color=NAVY)
ax[0].set(title="Purchases per customer (40+ grouped)", xlabel="Purchases in two years", ylabel="Customers")
ax[1].hist(np.log10(orders["value"].clip(lower=1)), bins=60, color=TEAL)
ax[1].set(title="Purchase value", xlabel="£, log scale", ylabel="Purchases")
ax[1].set_xticks([1, 2, 3, 4, 5], ["10", "100", "1K", "10K", "100K"])
fig.tight_layout()
fig.savefig(IMG + "eda-customers.png", bbox_inches="tight")

# %% [markdown]
# Two things matter for modelling:
#
# - **Heavy tails.** A median purchase is about £300, but the top 1% exceed £3,500 and one is £168K: many buyers are
#   wholesalers. Spend features need a log transform for any linear model, and tree models will handle them as ranks.
# - **Many one-time buyers.** 28% of customers bought once in two years. For them, "time between
#   purchases" does not exist, and that missingness is informative, not an error.

# %% [markdown]
# ## 1.3 Seasonality

# %%
dev_orders = orders[orders["t"] < DEV_END + pd.DateOffset(months=1)]
monthly = dev_orders.set_index("t").resample("MS").agg({"Invoice": "count", "CustomerID": "nunique"})
fig, ax = plt.subplots(figsize=(11, 3.4))
ax.plot(monthly.index, monthly["CustomerID"], color=NAVY, marker="o", ms=3, label="Customers buying")
ax.plot(monthly.index, monthly["Invoice"], color=TEAL, marker="o", ms=3, label="Purchases")
ax.set(title="Monthly purchases and buying customers, Dec 2009 to May 2011", ylabel="Count")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(IMG + "eda-seasonality.png", bbox_inches="tight")
monthly.T

# %% [markdown]
# Buying peaks from September to November (Christmas stock for a gift wholesaler) and drops in January and
# February. Only one autumn (2010) falls before the test period, so this is one season's evidence. Any label that looks 90 days ahead will inherit this: a snapshot taken in September looks into
# the peak, one taken in December looks into the trough. **Churn rates will move with the calendar, so the
# service must expect calibration to drift by season even when nothing is wrong with the model.**

# %% [markdown]
# ## 1.4 Defining churn
#
# In a retailer with no contracts, nobody "cancels". Churn has to be defined from silence. Two numbers drive
# the choice of window: how long active customers normally go between purchases, and how much the churn rate
# depends on the window.

# %%
gaps = dev_orders.groupby("CustomerID")["t"].diff().dt.days.dropna()
print("Days between consecutive purchases:")
print(gaps.quantile([0.25, 0.5, 0.75, 0.9, 0.95]).rename(lambda q: f"{q:.0%}").to_string())

# %%
snap_date = pd.Timestamp("2011-03-01")
active = orders[(orders["t"] < snap_date) & (orders["t"] >= snap_date - pd.Timedelta(days=365))]["CustomerID"].unique()
rows = []
for h in [30, 60, 90, 120, 180]:
    fut = orders[(orders["t"] >= snap_date) & (orders["t"] < snap_date + pd.Timedelta(days=h))]["CustomerID"]
    rows.append({"window_days": h, "share_with_no_purchase": 1 - np.isin(active, fut.unique()).mean()})
pd.DataFrame(rows).set_index("window_days").style.format("{:.1%}")

# %% [markdown]
# Half of repeat purchases come within about 23 days and 90% within about 118. A 30-day window would call most
# healthy customers churned; 180 days would leave too little data to train and evaluate (the data ends in Dec 2011).
#
# **Definition used:** at a snapshot date *t*, the population is every customer with a purchase in the 365 days
# before *t*. The customer is labelled churned if they make **no purchase in the 90 days from *t***.
#
# This is a *lapse* label, not permanent loss. How many "churned" customers come back soon after?

# %%
snaps = monthly_snapshots(lines, last=str(DEV_END.date()))
rows = []
for t in pd.to_datetime(["2010-12-01", "2011-01-01", "2011-02-01", "2011-03-01"]):  # day 180 before June
    sub = snaps[(snaps["as_of"] == t) & (snaps["churned"] == 1)]
    later = orders[(orders["t"] >= t + pd.Timedelta(days=90)) & (orders["t"] < t + pd.Timedelta(days=180))]
    rows.append({"snapshot": t.date(), "churned customers": len(sub),
                 "buy again in days 90-180": sub["CustomerID"].isin(set(later["CustomerID"])).mean()})
pd.DataFrame(rows).set_index("snapshot").style.format({"buy again in days 90-180": "{:.0%}"})

# %% [markdown]
# About a fifth (18-22%) of "churned" customers buy again in the following quarter. So the label means
# *"will not buy this quarter"*, which is what a retention campaign acts on, but it is noisy as a measure of
# lost customers. Two consequences: the achievable AUC is limited, and the model card must not describe
# these customers as lost for good.

# %% [markdown]
# ## 1.5 The snapshot design
#
# One row per customer per month, from 1 Dec 2010 (the first date with 365 days of history) to 1 Sep 2011
# (the last date whose 90-day outcome is fully observed). Only the development snapshots, December to May,
# are shown here.

# %%
by_snap = snaps.groupby("as_of").agg(customers=("churned", "size"), churn_rate=("churned", "mean"))
fig, ax = plt.subplots(figsize=(11, 3.2))
ax.bar(by_snap.index, by_snap["churn_rate"], width=20, color=NAVY)
for d, v in by_snap["churn_rate"].items():
    ax.text(d, v + 0.01, f"{v:.0%}", ha="center", fontsize=8)
ax.set(title="Churn rate by development snapshot", ylabel="Share churned", ylim=(0, 0.8))
fig.tight_layout()
fig.savefig(IMG + "eda-churn-by-snapshot.png", bbox_inches="tight")
by_snap.style.format({"churn_rate": "{:.1%}", "customers": "{:,}"})

# %% [markdown]
# Around 4,200-4,300 customers per snapshot. The churn rate drifts down from 67% in winter to 61% by May. With
# the autumn peak seen in 2010 (section 1.3), it should fall further once the 90-day window reaches September
# to November, which is where the 90-day windows of the July to September test snapshots fall. Three design
# decisions follow:
#
# - **Out-of-time evaluation only.** The same customer appears in many snapshots. A random split would put a
#   customer's March row in training and their April row in the test set, and the score would mostly measure
#   memory. Training uses earlier snapshots; testing uses later ones.
# - **Respect label maturity.** A model deployed on date *T* can only train on snapshots at least 90 days
#   older, because younger labels do not exist yet. The training code enforces this.
# - **Calibration will need watching.** The base rate moves with the season, so predicted probabilities from
#   a spring model will run high in autumn.
#
# One more check on the features themselves: the data starts in Dec 2009, so a customer's visible tenure grows
# with the snapshot date for reasons that have nothing to do with the customer.

# %%
first_purchase = orders.groupby("CustomerID")["t"].min()
rows = []
for t in pd.to_datetime(["2010-12-01", "2011-05-01"]):
    ids = snaps.loc[snaps["as_of"] == t, "CustomerID"]
    tenure = (t - first_purchase.loc[ids]).dt.days
    rows.append({"snapshot": t.date(), "median uncapped tenure (days)": tenure.median(),
                 "share at the 365-day cap or above": (tenure >= 365).mean()})
pd.DataFrame(rows).set_index("snapshot")

# %% [markdown]
# Measured from the first purchase in the data, tenure drifts upward month after month purely because the data
# gets older: in December 2010 nobody can show more than a year of history, by May 2011 45% can.
# A model would learn a relationship that breaks in production. Capping at 365 days is not enough, because whether
# a customer reaches the cap still depends on how much history exists before the snapshot. **Tenure is therefore
# measured inside the same 365-day window as every other feature: days since the first purchase in the last
# 12 months.** Every snapshot measures it the same way.

# %% [markdown]
# ## 1.6 Which signals relate to churn

# %%
def univariate_auc(col: pd.Series, y: pd.Series) -> tuple[float, str]:
    filled = col.fillna(col.max() * 2) if col.isna().any() else col
    auc = roc_auc_score(y, filled)
    return max(auc, 1 - auc), "higher means more churn" if auc > 0.5 else "higher means less churn"

uni = pd.DataFrame(
    [(FEATURE_LABELS[f], *univariate_auc(snaps[f], snaps["churned"])) for f in FEATURES],
    columns=["feature", "AUC alone", "direction"],
).sort_values("AUC alone", ascending=False)
uni.style.format({"AUC alone": "{:.3f}"}).hide(axis="index")

# %%
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
rec_bins = pd.cut(snaps["recency_days"], [0, 14, 30, 60, 90, 180, 365], include_lowest=True)
snaps.groupby(rec_bins, observed=True)["churned"].mean().plot.bar(ax=ax[0], color=NAVY, rot=0)
ax[0].set(title="By days since last purchase", xlabel="", ylabel="Churn rate", ylim=(0, 1))
ord_bins = pd.cut(snaps["orders_365"], [0, 1, 2, 4, 8, 16, 1000], labels=["1", "2", "3-4", "5-8", "9-16", "17+"])
snaps.groupby(ord_bins, observed=True)["churned"].mean().plot.bar(ax=ax[1], color=TEAL, rot=0)
ax[1].set(title="By purchases in last 12 months", xlabel="", ylim=(0, 1))
months = snaps["active_months_365"].clip(upper=12).astype(int)
snaps.groupby(months)["churned"].mean().plot.bar(ax=ax[2], color=ORANGE, rot=0)
ax[2].set(title="By months with a purchase (of 12)", xlabel="", ylim=(0, 1))
fig.tight_layout()
fig.savefig(IMG + "eda-churn-drivers.png", bbox_inches="tight")

# %%
corr = snaps[FEATURES].corr(method="spearman")
strong = (
    corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    .stack()
    .rename("spearman")
    .loc[lambda s: s.abs() > 0.8]
    .sort_values(key=np.abs, ascending=False)
)
strong.to_frame().style.format("{:.2f}")

# %%
buyer_type = snaps["avg_gap_days"].isna().map({True: "one purchase in 12 months", False: "repeat buyer"})
snaps.groupby(buyer_type)["churned"].agg(rows="size", churn_rate="mean").style.format(
    {"rows": "{:,}", "churn_rate": "{:.1%}"}
)

# %% [markdown]
# What the signals say:
#
# - **Frequency beats everything.** Purchases in the last year and the number of active months each reach an
#   AUC of about 0.76 on their own. Recency (0.71) is the classic churn signal but is weaker here, because a
#   wholesaler who buys every two months looks "recent" only half the time.
# - **The relationships are monotone but not linear.** Churn falls steeply from one to four purchases, then
#   flattens. A linear model on raw counts would miss this; logs or a tree model will not.
# - **Several features carry the same information**: purchases and active months in the last year (Spearman 0.96),
#   purchases and spend in the last 90 days (0.95), recency and recent activity (-0.87). This does not hurt a tree model's accuracy, but it makes single-feature
#   importances unreliable, so explanations later are reported with that caveat.
# - **Country adds almost nothing** (AUC 0.51), so it is left out of the model. It is still computed and
#   monitored: a shift in the UK share would be a meaningful drift signal.
# - **One-time buyers churn at about 85%, repeat buyers at about 53%.** The missing gap features encode this;
#   the model gets an explicit flag.

# %% [markdown]
# ## 1.7 Decisions carried into modelling and the service
#
# | Finding | Decision |
# |---|---|
# | 22.5% of lines have no customer | Model covers registered customers only; stated in the model card |
# | Same customers in every snapshot | Out-of-time splits only; never a random split |
# | Labels take 90 days to mature | Training data at deploy date *T* = snapshots up to *T* - 90 days |
# | Churn rate moves with the season | Recalibrate on the newest matured snapshot; monitor calibration, not just AUC |
# | Heavy-tailed spend, monotone non-linear effects | Gradient-boosted trees as the candidate, against a log-feature logistic regression and a recency rule |
# | Tenure drifts with data age | Tenure measured inside the 365-day window |
# | Label is a 90-day lapse, 18-22% return the next quarter | Expect a moderate AUC ceiling; describe the score as "no purchase this quarter" |
# | Strongly correlated features | Explanations by permutation importance on grouped features, with caveats |
