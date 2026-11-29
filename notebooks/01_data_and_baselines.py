# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 01 — Data Load, Date Splits & Baselines
# MAGIC **CSCI E-103 Final Project, Group 2 — Data Science track**
# MAGIC
# MAGIC Purpose:
# MAGIC 1. Load the Kaggle *Store Sales – Time Series Forecasting* (Favorita) files into a personal dev schema, so modeling does not block on the shared Bronze/Silver pipeline.
# MAGIC 2. Fix the evaluation windows the whole team will use.
# MAGIC 3. Score three naive baselines with RMSLE. Every model must beat these to be worth shipping.
# MAGIC
# MAGIC | Window | Dates | Days | Used for |
# MAGIC |---|---|---|---|
# MAGIC | Train | 2013-01-01 → 2017-07-14 | — | model fitting |
# MAGIC | Validation | 2017-07-15 → 2017-07-30 | 16 | early stopping / model selection |
# MAGIC | Test (holdout) | 2017-07-31 → 2017-08-15 | 16 | final score + incremental simulation |
# MAGIC
# MAGIC 16-day windows match the Kaggle forecast horizon (the official `test.csv` covers 16 days with no sales values).

# COMMAND ----------

dbutils.widgets.text("catalog", "final_sales_project_group_2", "Catalog")
dbutils.widgets.text("schema", "dev_felicia", "Dev schema")
dbutils.widgets.text("raw_path", "/Volumes/final_sales_project_group_2/dev_felicia/raw", "Folder with Kaggle CSVs")
dbutils.widgets.text("experiment", "", "MLflow experiment path (blank = /Users/<you>/csci_e103_sales_forecasting)")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
RAW_PATH = dbutils.widgets.get("raw_path").rstrip("/")

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

# One named experiment shared by notebooks 01 and 02
import mlflow
EXPERIMENT = (dbutils.widgets.get("experiment").strip()
              or f"/Users/{spark.sql('SELECT current_user()').first()[0]}/csci_e103_sales_forecasting")
mlflow.set_experiment(EXPERIMENT)
print(f"MLflow experiment: {EXPERIMENT}")
print(f"Writing to {CATALOG}.{SCHEMA}; reading CSVs from {RAW_PATH}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Load raw CSVs → dev Delta tables

# COMMAND ----------

FILES = ["train", "stores", "oil", "holidays_events", "transactions", "test"]  # test.csv: future promotions, no sales

for name in FILES:
    try:
        sdf = (spark.read
               .option("header", True)
               .option("inferSchema", True)
               .csv(f"{RAW_PATH}/{name}.csv"))
    except Exception as e:
        if name == "test":
            print("test.csv not found — skipping (only needed to forecast past 2017-08-15)")
            continue
        raise
    (sdf.write.mode("overwrite")
        .option("overwriteSchema", True)
        .saveAsTable(f"{CATALOG}.{SCHEMA}.raw_{name}"))
    print(f"raw_{name}: {sdf.count():,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Build the complete daily grid
# MAGIC Every store × family series gets one row per calendar day. Dates missing from `train.csv` (Dec 25 each year — stores closed) are kept as rows with `sales = NULL` and `is_closed = 1`, so lag features line up by date later and closures are never mistaken for zero demand.

# COMMAND ----------

import numpy as np
import pandas as pd

TRAIN_END = pd.Timestamp("2017-07-14")
VAL_START, VAL_END = pd.Timestamp("2017-07-15"), pd.Timestamp("2017-07-30")
TEST_START, TEST_END = pd.Timestamp("2017-07-31"), pd.Timestamp("2017-08-15")

train = spark.table(f"{CATALOG}.{SCHEMA}.raw_train").toPandas()
train["date"] = pd.to_datetime(train["date"])
train = train.drop(columns=["id"], errors="ignore")
dupes = train.duplicated(["store_nbr", "family", "date"]).sum()  # grain check
assert dupes == 0, f"train has {dupes} duplicate (store_nbr, family, date) rows"

all_dates = pd.date_range(train["date"].min(), train["date"].max(), freq="D")
series = train[["store_nbr", "family"]].drop_duplicates()
grid = (series.assign(_k=1)
        .merge(pd.DataFrame({"date": all_dates, "_k": 1}), on="_k")
        .drop(columns="_k"))
grid = grid.merge(train, on=["store_nbr", "family", "date"], how="left")
grid["is_closed"] = grid["sales"].isna().astype(int)
grid["onpromotion"] = grid["onpromotion"].fillna(0)

def assign_split(d):
    return np.select(
        [d <= TRAIN_END, (d >= VAL_START) & (d <= VAL_END), (d >= TEST_START) & (d <= TEST_END)],
        ["train", "val", "test"], default="other")

grid["split"] = assign_split(grid["date"])
grid = grid.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

print(f"Series: {len(series):,}  (stores={series.store_nbr.nunique()}, families={series.family.nunique()})")
print(f"Grid rows: {len(grid):,}; closed-day rows: {grid.is_closed.sum():,}")
print(grid.groupby("split")["date"].agg(["min", "max", "nunique"]))

# COMMAND ----------

(spark.createDataFrame(grid)
    .write.mode("overwrite").option("overwriteSchema", True)
    .saveAsTable(f"{CATALOG}.{SCHEMA}.sales_daily_grid"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Baselines
# MAGIC Each baseline forecasts a full 16-day window using only data on or before the window's cutoff date.
# MAGIC
# MAGIC | Baseline | Forecast for day *d* |
# MAGIC |---|---|
# MAGIC | `seasonal_naive_364` | sales on *d* − 364 days (same weekday, one year earlier) |
# MAGIC | `ma7_flat` | mean of the last 7 days before the window, held flat |
# MAGIC | `dow_mean_28` | mean of the same weekday over the last 4 weeks before the window |
# MAGIC
# MAGIC Metric: **RMSLE** = √mean[(log(1+ŷ) − log(1+y))²], the Kaggle competition metric. Closed days are excluded from scoring.

# COMMAND ----------

def rmsle(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    mask = ~np.isnan(y_true)
    return float(np.sqrt(np.mean((np.log1p(y_pred[mask]) - np.log1p(y_true[mask])) ** 2)))


def baseline_forecasts(grid, win_start, win_end):
    """Return one row per series x day in the window with all baseline predictions."""
    keys = ["store_nbr", "family"]
    cutoff = win_start - pd.Timedelta(days=1)
    hist = grid[grid["date"] <= cutoff]
    win = grid[(grid["date"] >= win_start) & (grid["date"] <= win_end)][keys + ["date", "sales"]].copy()

    # Seasonal naive: same weekday one year earlier (always before the cutoff)
    lag = grid[keys + ["date", "sales"]].rename(columns={"sales": "seasonal_naive_364"})
    lag["date"] = lag["date"] + pd.Timedelta(days=364)
    win = win.merge(lag, on=keys + ["date"], how="left")

    # 7-day mean before the window, flat
    last7 = hist[hist["date"] > cutoff - pd.Timedelta(days=7)]
    win = win.merge(last7.groupby(keys)["sales"].mean().rename("ma7_flat").reset_index(), on=keys, how="left")

    # Same-weekday mean over the last 28 days
    last28 = hist[hist["date"] > cutoff - pd.Timedelta(days=28)].assign(dow=lambda d: d["date"].dt.dayofweek)
    dow_mean = last28.groupby(keys + ["dow"])["sales"].mean().rename("dow_mean_28").reset_index()
    win = win.assign(dow=win["date"].dt.dayofweek).merge(dow_mean, on=keys + ["dow"], how="left").drop(columns="dow")

    for c in ["seasonal_naive_364", "ma7_flat", "dow_mean_28"]:
        win[c] = win[c].fillna(0.0)
    return win


BASELINES = ["seasonal_naive_364", "ma7_flat", "dow_mean_28"]
results, preds = [], []
for split_name, (ws, we) in {"val": (VAL_START, VAL_END), "test": (TEST_START, TEST_END)}.items():
    fc = baseline_forecasts(grid, ws, we).assign(split=split_name)
    preds.append(fc)
    for b in BASELINES:
        results.append({"split": split_name, "baseline": b, "rmsle": rmsle(fc["sales"], fc[b])})

baseline_scores = pd.DataFrame(results).pivot(index="baseline", columns="split", values="rmsle")[["val", "test"]]
baseline_scores = baseline_scores.sort_values("val")
display(baseline_scores.reset_index())

# COMMAND ----------

import mlflow

with mlflow.start_run(run_name="baselines"):
    mlflow.log_params({
        "train_end": str(TRAIN_END.date()),
        "val_window": f"{VAL_START.date()}..{VAL_END.date()}",
        "test_window": f"{TEST_START.date()}..{TEST_END.date()}",
    })
    for b, row in baseline_scores.iterrows():
        mlflow.log_metric(f"{b}_val_rmsle", row["val"])
        mlflow.log_metric(f"{b}_test_rmsle", row["test"])

baseline_preds = pd.concat(preds, ignore_index=True)
(spark.createDataFrame(baseline_preds)
    .write.mode("overwrite").option("overwriteSchema", True)
    .saveAsTable(f"{CATALOG}.{SCHEMA}.baseline_forecasts"))

best = baseline_scores.index[0]
print(f"Best baseline on validation: {best}  (val RMSLE {baseline_scores.loc[best, 'val']:.4f}, "
      f"test RMSLE {baseline_scores.loc[best, 'test']:.4f})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Quick data checks
# MAGIC Things the model notebook accounts for: series that never sell, long zero stretches before a store or family "opens", and the April 2016 earthquake spike.

# COMMAND ----------

hist = grid[grid["split"] == "train"]
per_series = hist.groupby(["store_nbr", "family"])["sales"].agg(total="sum")
last56 = (hist[hist["date"] > TRAIN_END - pd.Timedelta(days=56)]
          .groupby(["store_nbr", "family"])["sales"].sum().rename("last56"))
chk = per_series.join(last56)
print(f"Series with zero total sales:          {(chk.total == 0).sum()}")
print(f"Series with zero sales in last 56 days: {(chk.last56 == 0).sum()}")

daily_total = grid.groupby("date")["sales"].sum()
display(daily_total.loc["2016-03-15":"2016-05-31"].reset_index())