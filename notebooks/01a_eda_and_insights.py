# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 01a — Exploratory Analysis & Business Insights
# MAGIC **CSCI E-103 Final Project, Group 2 — Data Science track**
# MAGIC
# MAGIC Reads training-period data strictly through `2017-07-14` from **`silver`** (`final_sales_project_group_2.silver`) and publishes business insight tables directly to **`gold`** (`final_sales_project_group_2.gold`) for the Databricks SQL Dashboard.
# MAGIC
# MAGIC | # | Question | Output in `gold` schema |
# MAGIC |---|---|---|
# MAGIC | 1 | What does the data cover, and how complete is it? | — |
# MAGIC | 2 | What weekly, monthly and payday patterns drive demand? | `gold.gold_calendar_patterns` |
# MAGIC | 3 | Where is demand concentrated and how volatile is it? | `gold.gold_family_profile` |
# MAGIC | 4 | Which product families sell more during promotions? | `gold.gold_promo_performance_index` |
# MAGIC | 5 | How do holidays, the 2016 earthquake and oil prices relate to sales? | `gold.gold_holiday_effects`, `gold.gold_monthly_sales_oil`, `gold.gold_eda_findings` |
# MAGIC
# MAGIC **Reading the results:** these are **associations** in historical data, not proof that a promotion or holiday *caused* a change in sales.

# COMMAND ----------

# MAGIC %run ./00_feature_lib

# COMMAND ----------

import matplotlib.pyplot as plt
from pyspark.sql import functions as F

dbutils.widgets.text("catalog", "final_sales_project_group_2", "Catalog")
dbutils.widgets.text("silver_schema", "silver", "Silver / Input Schema")
dbutils.widgets.text("gold_schema", "gold", "Gold / Output Schema")

CATALOG = dbutils.widgets.get("catalog")
SILVER_SCHEMA = dbutils.widgets.get("silver_schema")
GOLD_SCHEMA = dbutils.widgets.get("gold_schema")

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SILVER_SCHEMA}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{GOLD_SCHEMA}")

S_TBL = lambda name: name if "." in name else f"{CATALOG}.{SILVER_SCHEMA}.{name}"
G_TBL = lambda name: name if "." in name else f"{CATALOG}.{GOLD_SCHEMA}.{name}"


def load_silver(name):
    return to_date(spark.table(S_TBL(name)).toPandas())


# Filter training period in Spark BEFORE .toPandas() to save driver memory
hist = to_date(
    spark.table(S_TBL("sales_daily_grid"))
    .filter(F.col("date") <= F.lit(str(TRAIN_END.date())))
    .toPandas()
)
stores, oil, holidays = load_silver("raw_stores"), load_silver("raw_oil"), load_silver("raw_holidays_events")
hist = hist.merge(stores.rename(columns={"type": "store_type"}), on="store_nbr", how="left")


def save_gold(df, name):
    (
        spark.createDataFrame(df)
        .write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", True)
        .saveAsTable(G_TBL(name))
    )
    print(f"Saved {G_TBL(name)} ({len(df):,} rows)")


FINDINGS = []

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Data profile

# COMMAND ----------

obs = hist[hist["sales"].notna()]
profile = pd.DataFrame([
    ("Date range", f"{hist['date'].min().date()} → {hist['date'].max().date()} ({hist['date'].nunique():,} days)"),
    ("Stores / product families / series", f"{hist['store_nbr'].nunique()} / {hist['family'].nunique()} / {hist[KEYS].drop_duplicates().shape[0]:,}"),
    ("Store-family-days recorded", f"{len(obs):,}"),
    ("Days with no record (stores closed, e.g. Dec 25)", f"{hist.loc[hist['sales'].isna(), 'date'].nunique()} dates"),
    ("Share of recorded days with zero sales", f"{(obs['sales'] == 0).mean():.1%}"),
    ("Series that never sold in training", f"{int((obs.groupby(KEYS)['sales'].sum() == 0).sum())}"),
    ("Share of recorded days with any promotion", f"{(obs['onpromotion'] > 0).mean():.1%}"),
], columns=["Measure", "Value"])
display(profile)
FINDINGS.append(f"{(obs['sales'] == 0).mean():.0%} of store-family-days have zero sales, so the model needs a log target and a rule for inactive series.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Calendar patterns: trend, weekday, payday

# COMMAND ----------

daily = obs.groupby("date")["sales"].sum()
monthly = daily.resample("MS").sum()

dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
d = daily.to_frame("sales")
d["dow"] = d.index.dayofweek
d["is_payday"] = (d.index.day == 15) | d.index.is_month_end
d["year"] = d.index.year
d["idx"] = d["sales"] / d.groupby("year")["sales"].transform("mean")
dow_index = d.groupby("dow")["idx"].mean()
payday_lift = d.loc[d["is_payday"], "idx"].mean() / d.loc[~d["is_payday"], "idx"].mean() - 1

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].plot(monthly.index, monthly.values / 1e6)
ax[0].set_title("Total monthly sales (millions of units)")
ax[1].bar(dow_names, dow_index.values)
ax[1].axhline(1, color="grey", lw=0.8)
ax[1].set_title("Weekday sales index (1.00 = average day)")
plt.tight_layout()
display(fig)

calendar_patterns = pd.DataFrame({
    "pattern": [f"weekday_{n}" for n in dow_names] + ["payday_vs_other_days"],
    "index_or_lift": list(dow_index.round(3)) + [round(payday_lift, 3)],
})
save_gold(calendar_patterns, "gold_calendar_patterns")

peak, low = dow_names[int(dow_index.idxmax())], dow_names[int(dow_index.idxmin())]
FINDINGS.append(f"Weekly cycle: {peak} averages {dow_index.max():.2f}x a typical day vs {low} at {dow_index.min():.2f}x, so weekday and same-weekday lags are core features.")
FINDINGS.append(
    f"Paydays (15th and month-end) run {payday_lift:+.1%} vs other days"
    + (", supporting the payday features." if abs(payday_lift) >= 0.02 else ", a small effect; payday features are kept but are not a major driver.")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Where demand is concentrated

# COMMAND ----------

fam = obs.groupby("family")["sales"].sum().sort_values(ascending=False)
fam_share = fam / fam.sum()
fam_daily = obs.groupby(["family", "date"])["sales"].sum().reset_index()
cv = fam_daily.groupby("family")["sales"].agg(lambda s: s.std() / s.mean() if s.mean() > 0 else np.nan)
family_profile = pd.DataFrame({
    "family": fam.index,
    "total_sales": fam.values,
    "share_of_sales": fam_share.values,
    "daily_volatility_cv": cv.reindex(fam.index).values,
})
family_profile["rank"] = np.arange(1, len(family_profile) + 1)
save_gold(family_profile, "gold_family_profile")

by_type = obs.groupby("store_type")["sales"].sum()
by_state = obs.groupby("state")["sales"].sum().sort_values(ascending=False)

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
fam_share.head(10).iloc[::-1].plot.barh(ax=ax[0])
ax[0].set_title("Top 10 product families, share of sales")
(by_state / by_state.sum()).head(8).iloc[::-1].plot.barh(ax=ax[1])
ax[1].set_title("Top states, share of sales")
plt.tight_layout()
display(fig)

top_n = min(5, len(fam_share))
FINDINGS.append(f"The top {top_n} of {len(fam_share)} families account for {fam_share.head(top_n).sum():.0%} of unit sales; {fam_share.index[0]} alone is {fam_share.iloc[0]:.0%}.")
FINDINGS.append(f"{by_state.index[0]} is the largest state at {by_state.iloc[0] / by_state.sum():.0%} of sales.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Promotional performance index
# MAGIC Each product family is compared **with itself, in the same store and the same month**: average sales on days with at least one item on promotion vs. days with none.

# COMMAND ----------

p = obs.assign(month=obs["date"].dt.to_period("M").astype(str), promo=obs["onpromotion"] > 0)
g = (
    p.groupby(KEYS + ["month", "promo"])["sales"]
    .mean()
    .unstack("promo")
    .rename(columns={False: "no_promo", True: "promo"})
    .dropna()
)
g = g[g["no_promo"] > 0]
g["ratio"] = g["promo"] / g["no_promo"]
promo_index = (
    g.reset_index()
    .groupby("family")
    .agg(matched_groups=("ratio", "size"), median_lift=("ratio", "median"))
    .assign(median_lift=lambda x: x["median_lift"] - 1)
)
promo_days = p.groupby("family")["promo"].mean().rename("share_of_days_promoted")
promo_index = (
    promo_index.join(promo_days)
    .reset_index()
    .query("matched_groups >= 20")
    .sort_values("median_lift", ascending=False)
)
promo_index["evidence"] = np.where(promo_index["matched_groups"] >= 200, "strong", "moderate")
save_gold(promo_index, "gold_promo_performance_index")
display(promo_index)

if len(promo_index):
    fig, ax = plt.subplots(figsize=(8, max(3, 0.3 * len(promo_index))))
    s = promo_index.set_index("family")["median_lift"].iloc[::-1]
    ax.barh(s.index, s.values * 100)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_title("Median sales difference on promotion days (%), same store-family-month")
    plt.tight_layout()
    display(fig)
    top = promo_index.iloc[0]
    FINDINGS.append(
        f"{top['family']} shows the largest promotion association: {top['median_lift']:+.0%} median sales on promotion days vs. comparable non-promotion days ({int(top['matched_groups'])} matched groups)."
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Holidays, the 2016 earthquake, and oil prices

# COMMAND ----------

h = holidays[
    (holidays["locale"] == "National")
    & (holidays["type"] != "Work Day")
    & (holidays["transferred"].astype(str).str.lower() != "true")
]
h = h[(h["date"] >= daily.index.min()) & (h["date"] <= daily.index.max())]
hol_dates = set(h["date"])
rows = []
for _, r in h.drop_duplicates("date").iterrows():
    if r["date"] not in daily.index:
        continue
    ref = [r["date"] + pd.Timedelta(weeks=k) for k in (-4, -3, -2, -1, 1, 2, 3, 4)]
    ref = [x for x in ref if x in daily.index and x not in hol_dates]
    if len(ref) >= 4:
        rows.append({
            "date": r["date"],
            "holiday_type": r["type"],
            "description": r["description"],
            "vs_same_weekday": daily[r["date"]] / daily[ref].mean() - 1,
        })
holiday_effects = pd.DataFrame(rows)
if len(holiday_effects):
    save_gold(holiday_effects, "gold_holiday_effects")
    by_type_h = holiday_effects.groupby("holiday_type")["vs_same_weekday"].agg(["median", "size"])
    display(by_type_h.reset_index())
    FINDINGS.append(
        f"National holidays: median {holiday_effects['vs_same_weekday'].median():+.0%} vs. the same weekday in surrounding weeks, varying widely by holiday, so holiday flags are matched to each store's location."
    )

q0, q1 = EARTHQUAKE
after = daily[q0:q1].sum()
prior_year = daily[q0 - pd.Timedelta(days=364) : q1 - pd.Timedelta(days=364)].sum()
if prior_year > 0:
    quake = after / prior_year - 1
    FINDINGS.append(
        f"30 days after the April 2016 earthquake, sales were {quake:+.0%} vs. the same period a year earlier"
        + ("; the spike (relief purchases) is flagged so the model does not learn it as normal demand." if quake > 0.03 else "; the period is flagged as a precaution.")
    )

oil_m = oil.set_index("date")["dcoilwtico"].sort_index().resample("MS").mean()
mo = pd.DataFrame({"sales": monthly, "oil_price": oil_m}).dropna()
mo["sales_mom_pct"] = mo["sales"].pct_change()
mo["oil_mom_pct"] = mo["oil_price"].pct_change()
level_corr = mo["sales"].corr(mo["oil_price"])
change_corr = mo["sales_mom_pct"].corr(mo["oil_mom_pct"])
save_gold(mo.reset_index().rename(columns={"index": "month"}), "gold_monthly_sales_oil")

fig, ax1 = plt.subplots(figsize=(14, 4))
ax1.plot(mo.index, mo["sales"] / 1e6, label="Monthly sales (M units)")
ax2 = ax1.twinx()
ax2.plot(mo.index, mo["oil_price"], color="tab:orange", label="Oil price (USD)")
ax1.set_title("Monthly sales vs. oil price")
fig.legend(loc="upper center", ncol=2)
plt.tight_layout()
display(fig)
FINDINGS.append(
    f"Oil: monthly sales vs. oil price correlation is {level_corr:+.2f} in levels but {change_corr:+.2f} in month-over-month changes; the level figure mostly reflects opposite long-run trends, so oil is a weak short-term signal (kept as a lagged feature)."
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Key findings

# COMMAND ----------

summary = pd.DataFrame({"#": range(1, len(FINDINGS) + 1), "finding": FINDINGS})
save_gold(summary, "gold_eda_findings")
for i, f in enumerate(FINDINGS, 1):
    print(f"{i}. {f}")