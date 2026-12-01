# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — Data Load, Date Splits & Baselines (`dev_pruthvi`)
# MAGIC **CSCI E-103 Final Project, Group 2 — Data Science track**
# MAGIC
# MAGIC Configured to write all tables into `final_sales_project_group_2.dev_pruthvi`.
# MAGIC Includes smart fallback: if Kaggle CSVs are not in `dev_pruthvi/raw`, it automatically checks `dev_felicia/raw` or copies `raw_*` Delta tables from `dev_felicia` into `dev_pruthvi` so your personal schema is 100% self-contained!

# COMMAND ----------

# MAGIC %run ./00_feature_lib

# COMMAND ----------

# DBTITLE 1,Configure widgets: catalog, schemas, raw path
dbutils.widgets.text("catalog", "cscie103_catalog", "Catalog")
dbutils.widgets.text("silver_schema", "dev_pruthvi", "Silver / Input Schema")
dbutils.widgets.text("gold_schema", "dev_pruthvi", "Gold / Output Schema")
dbutils.widgets.text("raw_path", "/Volumes/cscie103_catalog/dev_pruthvi/raw", "Folder with Kaggle CSVs")
dbutils.widgets.text("fallback_schema", "dev_felicia", "Teammate schema fallback if raw CSVs live there")
dbutils.widgets.dropdown("ingest_raw_csvs", "true", ["true", "false"], "Populate raw_* tables into silver_schema")

CATALOG = dbutils.widgets.get("catalog")
SILVER_SCHEMA = dbutils.widgets.get("silver_schema")
GOLD_SCHEMA = dbutils.widgets.get("gold_schema")
RAW_PATH = dbutils.widgets.get("raw_path").rstrip("/")
FALLBACK_SCHEMA = dbutils.widgets.get("fallback_schema").strip()
INGEST_RAW = dbutils.widgets.get("ingest_raw_csvs") == "true"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SILVER_SCHEMA}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{GOLD_SCHEMA}")
print(f"Target Silver schema: {CATALOG}.{SILVER_SCHEMA} | Target Gold schema: {CATALOG}.{GOLD_SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Load `raw_*` Delta Tables into `dev_pruthvi`
# MAGIC Checks your `raw_path` Volume first; if CSVs haven't been uploaded to `dev_pruthvi` yet, it seamlessly reads from `dev_felicia`'s Volume or `raw_*` tables so your run succeeds on the first click.

# COMMAND ----------

# DBTITLE 1,Load raw_* Delta tables with working fallbacks
FILES = ["train", "stores", "oil", "holidays_events", "transactions", "test"]

if INGEST_RAW:
    for name in FILES:
        target_tbl = f"{CATALOG}.{SILVER_SCHEMA}.raw_{name}"
        sdf = None

        # 1. Try reading CSV from RAW_PATH (e.g., /Volumes/.../dev_pruthvi/raw)
        try:
            csv_path = f"{RAW_PATH}/{name}.csv"
            dbutils.fs.ls(csv_path)  # fail fast if the volume or file is missing
            sdf = (
                spark.read.option("header", True)
                .option("inferSchema", True)
                .csv(csv_path)
            )
            src_info = csv_path
        except Exception:
            # 2. Try reading CSV from teammate's Volume (/Volumes/.../dev_felicia/raw)
            alt_path = f"/Volumes/{CATALOG}/{FALLBACK_SCHEMA}/raw/{name}.csv"
            try:
                dbutils.fs.ls(alt_path)  # fail fast if the volume or file is missing
                sdf = (
                    spark.read.option("header", True)
                    .option("inferSchema", True)
                    .csv(alt_path)
                )
                src_info = alt_path
            except Exception:
                # 3. Try cloning from teammate's raw_* Delta table if already loaded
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
# MAGIC ## 2. Build Complete Daily Grid in Distributed PySpark (`dev_pruthvi.sales_daily_grid`)

# COMMAND ----------

from pyspark.sql import functions as F

raw_train_sdf = (
    spark.table(f"{CATALOG}.{SILVER_SCHEMA}.raw_train")
    .withColumn("date", F.to_date("date"))
    .drop("id")
)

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

display(
    spark.table(f"{CATALOG}.{SILVER_SCHEMA}.sales_daily_grid")
    .groupBy("split")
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
# MAGIC ## 3. Score Three Naive Statistical Baselines & Save to `dev_pruthvi.baseline_forecasts`

# COMMAND ----------

import mlflow

recent_grid = to_date(
    spark.table(f"{CATALOG}.{SILVER_SCHEMA}.sales_daily_grid")
    .filter(F.col("date") >= "2016-07-01")
    .toPandas()
)


def baseline_forecasts(grid, win_start, win_end):
    cutoff = win_start - pd.Timedelta(days=1)
    hist = grid[grid["date"] <= cutoff]
    win = grid[(grid["date"] >= win_start) & (grid["date"] <= win_end)][KEYS + ["date", "sales"]].copy()

    lag = grid[KEYS + ["date", "sales"]].rename(columns={"sales": "seasonal_naive_364"}).copy()
    lag["date"] = lag["date"] + pd.Timedelta(days=364)
    win = win.merge(lag, on=KEYS + ["date"], how="left")

    last7 = hist[hist["date"] > cutoff - pd.Timedelta(days=7)]
    win = win.merge(last7.groupby(KEYS)["sales"].mean().rename("ma7_flat").reset_index(), on=KEYS, how="left")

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

with mlflow.start_run(run_name="statistical_baselines"):
    mlflow.set_tags({"project": "csci-e103-group-2", "track": "data-science", "schema": SILVER_SCHEMA})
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
print(f"Best baseline on validation: {best} (val RMSLE {baseline_scores.loc[best, 'val']:.4f})")