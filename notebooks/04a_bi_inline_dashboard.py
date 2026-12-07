# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 04a - BI Analyst: Inline Dashboard
# MAGIC **CSCI E-103 Final Project, Group 2 - BI Analyst track**
# MAGIC
# MAGIC Dashboard visualization directly from the `gold_bi_*` tables built from `04_bi_daily_reporting` (in `bi_schema`) and the `01a` insight tables (in `science_schema`).
# MAGIC
# MAGIC These are created solely if the Databricks dashboard does not export correctly.

# COMMAND ----------

dbutils.widgets.text("catalog", "final_sales_project_group_2", "Catalog")
dbutils.widgets.text("science_schema", "dev_felicia", "Schema with Science gold + EDA tables (read)")
dbutils.widgets.text("bi_schema", "dev_felicia", "Schema with BI tables (written by 04)")
CATALOG = dbutils.widgets.get("catalog")
SCI = dbutils.widgets.get("science_schema")
BI = dbutils.widgets.get("bi_schema")

# Science / EDA tables
TS = lambda name: f"{CATALOG}.{SCI}.{name}"

# BI tables built by 04_bi_daily_reporting
TB = lambda name: f"{CATALOG}.{BI}.{name}"

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

# BI tables vs. Science/EDA tables
def load(name, order=None):
    fq = TB(name) if name.startswith("gold_bi_") else TS(name)
    df = spark.table(fq).toPandas()
    return df.sort_values(order) if order else df

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. KPI strip

# COMMAND ----------

k = load("gold_bi_kpis").iloc[0]
fig, ax = plt.subplots(1, 4, figsize=(14, 2.2))
cards = [("WAPE", f"{k['wape']:.1%}", "weighted abs. % error"),
         ("RMSLE", f"{k['rmsle']:.3f}", "Kaggle metric (lower is better)"),
         ("Bias", f"{k['bias_pct']:+.2f}%", "predicted vs. actual total"),
         ("Scored forecasts", f"{int(k['scored_rows']):,}", f"through {pd.Timestamp(k['latest_forecast_date']).date()}, model v{int(k['latest_model_version'])}")]
for a, (t, v, s) in zip(ax, cards):
    a.axis("off")
    a.text(0.5, 0.72, v, ha="center", fontsize=26, weight="bold")
    a.text(0.5, 0.42, t, ha="center", fontsize=12)
    a.text(0.5, 0.18, s, ha="center", fontsize=8, color="grey")
fig.suptitle(f"Forecast health (refreshed {pd.Timestamp(k['refreshed_at']):%Y-%m-%d %H:%M} UTC)", y=1.05)
plt.tight_layout(); display(fig)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Forecast

# COMMAND ----------

fva = load("gold_bi_forecast_vs_actual_daily", "target_date")
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(fva["target_date"], fva["predicted_total"] / 1e3, label="Forecast", marker="o", ms=3)
ax.plot(fva["target_date"], fva["actual_total"] / 1e3, label="Actual", marker="o", ms=3)
ax.set_title("Forecast vs. actual daily units (all stores and families); days without actuals show forecast only")
ax.set_ylabel("Units (thousands)"); ax.legend(); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
plt.tight_layout(); display(fig)

# COMMAND ----------

hz = load("gold_bi_accuracy_by_horizon", "horizon_day")
tr = load("gold_bi_accuracy_trend", "forecast_date")
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].plot(hz["horizon_day"], hz["rmsle"], marker="o", label="RMSLE")
ax[0].set_xlabel("Forecast horizon (days ahead)"); ax[0].set_ylabel("RMSLE")
ax0b = ax[0].twinx(); ax0b.plot(hz["horizon_day"], hz["wape"] * 100, color="tab:orange", marker="s", label="WAPE %")
ax0b.set_ylabel("WAPE %"); ax0b.grid(False)
ax[0].set_title("Accuracy by horizon")
ax[1].plot(tr["forecast_date"], tr["rmsle"], marker="o")
ax[1].set_title("RMSLE by forecast date (drift check)"); ax[1].set_ylabel("RMSLE")
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
plt.tight_layout(); display(fig)

# COMMAND ----------

fam = load("gold_bi_family_accuracy", "wape")
fig, ax = plt.subplots(1, 2, figsize=(14, 8))
ax[0].barh(fam["family"], fam["wape"] * 100); ax[0].set_title("WAPE % by product family (lower is better)")
ax[1].barh(fam["family"], fam["bias_pct"], color=["tab:red" if v < 0 else "tab:green" for v in fam["bias_pct"]])
ax[1].set_title("Bias % (red = under-forecast)"); ax[1].axvline(0, color="grey", lw=0.8)
plt.tight_layout(); display(fig)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Demand drivers

# COMMAND ----------

st = load("gold_bi_sales_trend", "date")
fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(pd.to_datetime(st["date"]), st["total_sales"] / 1e3, alpha=0.35, label="Daily")
ax.plot(pd.to_datetime(st["date"]), st["ma7_sales"] / 1e3, label="7-day average")
ax.set_title("Total daily unit sales"); ax.set_ylabel("Units (thousands)"); ax.legend()
plt.tight_layout(); display(fig)

# COMMAND ----------

cal = load("gold_calendar_patterns")
promo = load("gold_promo_performance_index", "median_lift")
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
ax[0].bar(cal["pattern"].str.replace("weekday_", "").str.replace("payday_vs_other_days", "Payday lift"),
          cal["index_or_lift"]); ax[0].axhline(1, color="grey", lw=0.8)
ax[0].set_title("Weekday index (1.00 = average) and payday lift")
ax[1].barh(promo["family"], promo["median_lift"] * 100)
ax[1].set_title("Median sales difference on promotion days (%)\nassociation, not proof of cause")
plt.tight_layout(); display(fig)

# COMMAND ----------

hol = load("gold_holiday_effects", "date")
oil = load("gold_monthly_sales_oil", "date")
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].bar(pd.to_datetime(hol["date"]), hol["vs_same_weekday"] * 100, width=10)
ax[0].set_title("National holidays: % vs. same weekday in surrounding weeks")
ax[1].plot(pd.to_datetime(oil["date"]), oil["sales"] / 1e6, label="Monthly sales (M units)")
ax1b = ax[1].twinx(); ax1b.plot(pd.to_datetime(oil["date"]), oil["oil_price"], color="tab:orange", label="Oil price (USD)"); ax1b.grid(False)
ax[1].set_title("Monthly sales vs. oil price")
plt.tight_layout(); display(fig)

# COMMAND ----------

sbs = load("gold_bi_sales_by_state").groupby("state", as_index=False)["total_sales"].sum().sort_values("total_sales")
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(sbs["state"], sbs["total_sales"] / 1e3); ax.set_title("Unit sales by state, last 90 days (thousands)")
plt.tight_layout(); display(fig)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Analysts Only

# COMMAND ----------

sa = load("gold_bi_store_accuracy", "wape", ).tail(15)
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(sa["store_nbr"].astype(str) + " " + sa["city"], sa["wape"] * 100)
ax.set_title("15 hardest stores to forecast (WAPE %)")
plt.tight_layout(); display(fig)