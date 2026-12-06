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
# MAGIC 1. Populate Silver input tables (`final_sales_project_group_2.silver`) if Data Engineering tables are not yet published, using volume/table fallbacks.
# MAGIC 2. Build the complete daily grid in **distributed PySpark** (`silver.sales_daily_grid`) with grain duplicate validation.
# MAGIC 3. Score three naive baselines with RMSLE and write baseline predictions to Gold (`gold.baseline_forecasts`).
# MAGIC
# MAGIC | Window | Dates | Days | Used for |
# MAGIC |---|---|---|---|
# MAGIC | Train | 2013-01-01 → 2017-07-14 | — | model fitting |
# MAGIC | Validation | 2017-07-15 → 2017-07-30 | 16 | early stopping / model selection |
# MAGIC | Test (holdout) | 2017-07-31 → 2017-08-15 | 16 | final score + incremental simulation |

# COMMAND ----------

# MAGIC %run ./00_feature_lib

# COMMAND ----------

import mlflow
from pyspark.sql import functions as F

dbutils.widgets.text("catalog", "final_sales_project_group_2", "Catalog")
dbutils.widgets.text("silver_schema", "silver", "Silver / Input Schema")
dbutils.widgets.text("gold_schema", "gold", "Gold / Output Schema")
dbutils.widgets.text("raw_path", "/Volumes/final_sales_project_group_2/silver/raw", "Folder with Kaggle CSVs")
dbutils.widgets.text("fallback_schema", "dev_felicia", "Fallback schema if raw CSVs live there")
dbutils.widgets.dropdown("ingest_raw_csvs", "false", ["true", "false"], "Populate raw_* tables into silver_schema")
dbutils.widgets.text("experiment", "", "MLflow experiment path (blank = /Users/<you>/csci_e103_sales_forecasting)")

CATALOG = dbutils.widgets.get("catalog")
SILVER_SCHEMA = dbutils.widgets.get("silver_schema")
GOLD_SCHEMA = dbutils.widgets.get("gold_schema")
RAW_PATH = dbutils.widgets.get("raw_path").rstrip("/")
FALLBACK_SCHEMA = dbutils.widgets.get("fallback_schema").strip()
INGEST_RAW = dbutils.widgets.get("ingest_raw_csvs") == "true"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SILVER_SCHEMA}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{GOLD_SCHEMA}")

EXPERIMENT = (
    dbutils.widgets.get("experiment").strip()
    or f"/Users/{spark.sql('SELECT current_user()').first()[0]}/csci_e103_sales_forecasting"
)
mlflow.set_experiment(EXPERIMENT)
print(f"MLflow experiment: {EXPERIMENT}")
print(f"Silver schema: {CATALOG}.{SILVER_SCHEMA} | Gold schema: {CATALOG}.{GOLD_SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Load raw CSVs → Silver Delta tables (with Volume & Table Fallbacks)

# COMMAND ----------

FILES = ["train", "stores", "oil", "holidays_events", "transactions", "test"]

if INGEST_RAW:
    for name in FILES:
        target_tbl = f"{CATALOG}.{SILVER_SCHEMA}.raw_{name}"
        sdf = None

        try:
            csv_path = f"{RAW_PATH}/{name}.csv"
            dbutils.fs.ls(csv_path)
            sdf = spark.read.option("header", True).option("inferSchema", True).csv(csv_path)
            src_info = csv_path
        except Exception:
            alt_path = f"/Volumes/{CATALOG}/{FALLBACK_SCHEMA}/raw/{name}.csv"
            try:
                dbutils.fs.ls(alt_path)
                sdf = spark.read.option("header", True).option("inferSchema", True).csv(alt_path)
                src_info = alt_path
            except Exception:
                alt_tbl = f"{CATALOG}.{FALLBACK_SCHEMA}.raw_{name}"
                if spark.catalog.tableExists(alt_tbl):
                    sdf = spark.table(alt_tbl)
                    src_info = alt_tbl
                elif name == "test":
                    print("test.csv not found — skipping (only needed to forecast past 2017-08-15)")
                    continue
                else:
                    raise FileNotFoundError(
                        f"Could not find {name}.csv in {RAW_PATH}, {alt_path}, or table {alt_tbl}"
                    )

        (
            sdf.write.format("delta")
            .mode("overwrite")
            .option("overwriteSchema", True)
            .saveAsTable(target_tbl)
        )
        print(f"Saved {target_tbl} ({sdf.count():,} rows) from {src_info}")
else:
    print(f"Skipping raw load — using existing raw_* tables in {CATALOG}.{SILVER_SCHEMA}.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Build the complete daily grid in Distributed PySpark
# MAGIC Every store × family series gets one row per calendar day. Dates missing from `train.csv` (Dec 25 each year — stores closed) are kept as rows with `sales = NULL` and `is_closed = 1`, so lag features line up by date later and closures are never mistaken for zero demand.

# COMMAND ----------

raw_train_sdf = (
    spark.table(f"{CATALOG}.{SILVER_SCHEMA}.raw_train")
    .withColumn("date", F.to_date("date"))
    .drop("id")
)

# Distributed grain check: verify zero duplicate (store_nbr, family, date) rows
total_rows = raw_train_sdf.count()
distinct_grain = raw_train_sdf.select("store_nbr", "family", "date").distinct().count()
dupes = total_rows - distinct_grain
assert dupes == 0, f"raw_train has {dupes} duplicate (store_nbr, family, date) rows"

bounds = raw_train_sdf.agg(F.min("date").alias("min_d"), F.max("date").alias("max_d")).collect()[0]
all_dates_sdf = spark.sql(
    f"SELECT explode(sequence(DATE '{bounds['min_d']}', DATE '{bounds['max_d']}', INTERVAL 1 DAY)) AS date"
)
series_sdf = raw_train_sdf.select("store_nbr", "family").distinct()

grid_sdf = (
    series_sdf.crossJoin(all_dates_sdf)
    .join(raw_train_sdf, on=["store_nbr", "family", "date"], how="left")
    .withColumn("is_closed", F.when(F.col("sales").isNull(), F.lit(1)).otherwise(F.lit(0)))
    .withColumn("onpromotion", F.coalesce(F.col("onpromotion"), F.lit(0)).cast("double"))
    .withColumn(
        "split",
        F.when(F.col("date") <= F.lit(str(TRAIN_END.date())), F.lit("train"))
        .when(
            (F.col("date") >= F.lit(str(VAL_START.date()))) & (F.col("date") <= F.lit(str(VAL_END.date()))),
            F.lit("val"),
        )
        .when(
            (F.col("date") >= F.lit(str(TEST_START.date()))) & (F.col("date") <= F.lit(str(TEST_END.date()))),
            F.lit("test"),
        )
        .otherwise(F.lit("other")),
    )
)

(
    grid_sdf.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", True)
    .saveAsTable(f"{CATALOG}.{SILVER_SCHEMA}.sales_daily_grid")
)

saved_grid_sdf = spark.table(f"{CATALOG}.{SILVER_SCHEMA}.sales_daily_grid")
display(
    saved_grid_sdf.groupBy("split")
    .agg(
        F.min("date").alias("min_date"),
        F.max("date").alias("max_date"),
        F.countDistinct("date").alias("days"),
        F.count("*").alias("rows"),
    )
    .orderBy("min_date")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Baselines
# MAGIC Each baseline forecasts a full 16-day window using only data on or before the window's cutoff date, loading only the trailing lookback slice needed for 364-day lags.

# COMMAND ----------

recent_grid = to_date(
    saved_grid_sdf.filter(F.col("date") >= "2016-07-01").toPandas()
)


def baseline_forecasts(grid, win_start, win_end):
    """Return one row per series x day in the window with all baseline predictions."""
    cutoff = win_start - pd.Timedelta(days=1)
    hist = grid[grid["date"] <= cutoff]
    win = grid[(grid["date"] >= win_start) & (grid["date"] <= win_end)][KEYS + ["date", "sales"]].copy()

    # Seasonal naive: same weekday one year earlier (always before the cutoff)
    lag = grid[KEYS + ["date", "sales"]].rename(columns={"sales": "seasonal_naive_364"}).copy()
    lag["date"] = lag["date"] + pd.Timedelta(days=364)
    win = win.merge(lag, on=KEYS + ["date"], how="left")

    # 7-day mean before the window, flat
    last7 = hist[hist["date"] > cutoff - pd.Timedelta(days=7)]
    win = win.merge(last7.groupby(KEYS)["sales"].mean().rename("ma7_flat").reset_index(), on=KEYS, how="left")

    # Same-weekday mean over the last 28 days
    last28 = hist[hist["date"] > cutoff - pd.Timedelta(days=28)].assign(dow=lambda d: d["date"].dt.dayofweek)
    dow_mean = last28.groupby(KEYS + ["dow"])["sales"].mean().rename("dow_mean_28").reset_index()
    win = win.assign(dow=win["date"].dt.dayofweek).merge(dow_mean, on=KEYS + ["dow"], how="left").drop(columns="dow")

    for c in ["seasonal_naive_364", "ma7_flat", "dow_mean_28"]:
        win[c] = win[c].fillna(0.0)
    return win


BASELINES = ["seasonal_naive_364", "ma7_flat", "dow_mean_28"]
results, preds = [], []
for split_name, (ws, we) in {"val": (VAL_START, VAL_END), "test": (TEST_START, TEST_END)}.items():
    fc = baseline_forecasts(recent_grid, ws, we).assign(split=split_name)
    preds.append(fc)
    for b in BASELINES:
        results.append({"split": split_name, "baseline": b, "rmsle": rmsle(fc["sales"], fc[b])})

baseline_scores = pd.DataFrame(results).pivot(index="baseline", columns="split", values="rmsle")[["val", "test"]]
baseline_scores = baseline_scores.sort_values("val")
display(baseline_scores.reset_index())

# COMMAND ----------

with mlflow.start_run(run_name="baselines"):
    mlflow.set_tags({"project": "csci-e103-group-2", "track": "data-science", "model_family": "naive-baselines", "schema": GOLD_SCHEMA})
    mlflow.log_params({
        "train_end": str(TRAIN_END.date()),
        "val_window": f"{VAL_START.date()}..{VAL_END.date()}",
        "test_window": f"{TEST_START.date()}..{TEST_END.date()}",
    })
    for b, row in baseline_scores.iterrows():
        mlflow.log_metric(f"{b}_val_rmsle", row["val"])
        mlflow.log_metric(f"{b}_test_rmsle", row["test"])

baseline_preds = pd.concat(preds, ignore_index=True)
(
    spark.createDataFrame(baseline_preds)
    .write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", True)
    .saveAsTable(f"{CATALOG}.{GOLD_SCHEMA}.baseline_forecasts")
)

best = baseline_scores.index[0]
print(
    f"Best baseline on validation: {best}  (val RMSLE {baseline_scores.loc[best, 'val']:.4f}, "
    f"test RMSLE {baseline_scores.loc[best, 'test']:.4f})"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Quick data checks (Distributed Spark)
# MAGIC Things `02_features_and_lightgbm` accounts for: series that never sell, long zero stretches before a store or family "opens", and the April 2016 earthquake spike.

# COMMAND ----------

hist_sdf = saved_grid_sdf.filter(F.col("split") == "train")
last56_cutoff = str((TRAIN_END - pd.Timedelta(days=56)).date())

chk_sdf = hist_sdf.groupBy("store_nbr", "family").agg(
    F.coalesce(F.sum("sales"), F.lit(0.0)).alias("total"),
    F.coalesce(F.sum(F.when(F.col("date") > F.lit(last56_cutoff), F.col("sales"))), F.lit(0.0)).alias("last56"),
)

zero_counts = chk_sdf.agg(
    F.sum(F.when(F.col("total") == 0, 1).otherwise(0)).alias("zero_total"),
    F.sum(F.when(F.col("last56") == 0, 1).otherwise(0)).alias("zero_last56"),
).collect()[0]

print(f"Series with zero total sales:          {zero_counts['zero_total']}")
print(f"Series with zero sales in last 56 days: {zero_counts['zero_last56']}")

quake_daily_sdf = (
    saved_grid_sdf.filter((F.col("date") >= "2016-03-15") & (F.col("date") <= "2016-05-31"))
    .groupBy("date")
    .agg(F.sum("sales").alias("sales"))
    .orderBy("date")
)
display(quake_daily_sdf)