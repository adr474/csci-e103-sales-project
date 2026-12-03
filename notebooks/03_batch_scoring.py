# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 03 — Daily Batch Scoring (Model in the Pipeline)
# MAGIC **CSCI E-103 Final Project, Group 2 — Data Science track**
# MAGIC
# MAGIC Loads the production model from Unity Catalog by alias (`models:/final_sales_project_group_2.gold.sales_forecaster@champion`), reads trailing 400-day inputs from **`silver`**, forecasts the next 16 days with strict cutoff masking across `sales`, `oil`, and `transactions`, and **MERGEs** insert-only forecasts into **`gold`**. Finally, computes full forecast accuracy metrics (`RMSLE`, `MAE`, `RMSE`, `WAPE`, `bias_pct`) in **distributed PySpark SQL**.
# MAGIC
# MAGIC | Output table in `gold` | Grain | Used by |
# MAGIC |---|---|---|
# MAGIC | `gold.gold_forecasts` | forecast_date × target_date × store × family × model_version | dashboard: forecast ledger (insert-only) |
# MAGIC | `gold.gold_forecast_vs_actual_detail` | forecast_date × target_date × store × family × model_version | dashboard: store, city, family & promo slicing |
# MAGIC | `gold.gold_forecast_accuracy` | forecast_date × horizon_day × model_version | dashboard: model accuracy & drift over time |

# COMMAND ----------

import importlib.util

if importlib.util.find_spec("lightgbm") is None:
    get_ipython().run_line_magic("pip", "install lightgbm==4.5.0 --quiet")
    dbutils.library.restartPython()
else:
    print("LightGBM is already pre-installed on this Databricks ML Runtime cluster.")

# COMMAND ----------

# MAGIC %run ./00_feature_lib

# COMMAND ----------

import mlflow
from mlflow.artifacts import load_dict
from mlflow.tracking import MlflowClient
from pyspark.sql import functions as F

dbutils.widgets.text("catalog", "final_sales_project_group_2", "Catalog")
dbutils.widgets.text("silver_schema", "silver", "Silver / Input Schema")
dbutils.widgets.text("gold_schema", "gold", "Gold / Output & Registry Schema")
dbutils.widgets.text("source_table", "sales_daily_grid", "Silver source table (date, store_nbr, family, sales, onpromotion)")
dbutils.widgets.dropdown("run_mode", "replay", ["replay", "daily"], "Run mode")
dbutils.widgets.text("cutoff_date", "", "Cutoff date (daily mode; blank = latest actuals)")
dbutils.widgets.text("replay_days", "16", "Days to replay (replay mode)")
dbutils.widgets.text("model_alias", "champion", "Model alias")

CATALOG = dbutils.widgets.get("catalog")
SILVER_SCHEMA = dbutils.widgets.get("silver_schema")
GOLD_SCHEMA = dbutils.widgets.get("gold_schema")
SOURCE = dbutils.widgets.get("source_table")
RUN_MODE = dbutils.widgets.get("run_mode")
CUTOFF = dbutils.widgets.get("cutoff_date").strip()
REPLAY_DAYS = int(dbutils.widgets.get("replay_days"))
ALIAS = dbutils.widgets.get("model_alias")

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{GOLD_SCHEMA}")

MODEL_NAME = f"{CATALOG}.{GOLD_SCHEMA}.sales_forecaster"
S_TBL = lambda name: name if "." in name else f"{CATALOG}.{SILVER_SCHEMA}.{name}"
G_TBL = lambda name: name if "." in name else f"{CATALOG}.{GOLD_SCHEMA}.{name}"

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()

# Resolve the alias once, then load that exact version and the feature spec saved with it
mv = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
MODEL_VERSION, MODEL_RUN_ID = str(mv.version), mv.run_id
model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{MODEL_VERSION}")
spec = load_dict(f"runs:/{MODEL_RUN_ID}/feature_spec.json")
MODEL_FEATURES = spec["features"]
assert MODEL_FEATURES == FEATURES, "Feature list differs from the one this model was trained with"
print(f"Loaded {MODEL_NAME} v{MODEL_VERSION} (@{ALIAS}, run {MODEL_RUN_ID[:8]})")

# Determine cutoffs first so we only pull the required 400-day lookback slice from Silver
LOOKBACK_DAYS = 400  # covers lag_364 + rolling windows

max_actual_row = (
    spark.table(S_TBL(SOURCE))
    .filter(F.col("sales").isNotNull())
    .agg(F.max("date").alias("max_d"))
    .collect()[0]["max_d"]
)
last_actual = pd.Timestamp(max_actual_row)

if RUN_MODE == "daily":
    cutoffs = [pd.Timestamp(CUTOFF) if CUTOFF else last_actual]
else:
    cutoffs = [VAL_END + pd.Timedelta(days=i) for i in range(REPLAY_DAYS)]

earliest_needed = str((min(cutoffs) - pd.Timedelta(days=LOOKBACK_DAYS)).date())
print(f"Running {len(cutoffs)} cutoff(s) ({cutoffs[0].date()} -> {cutoffs[-1].date()}); reading {CATALOG}.{SILVER_SCHEMA} from {earliest_needed}")

source = to_date(
    spark.table(S_TBL(SOURCE))
    .filter(F.col("date") >= earliest_needed)
    .select("date", "store_nbr", "family", "sales", "onpromotion")
    .toPandas()
)
stores = to_date(spark.table(S_TBL("raw_stores")).toPandas())
oil = to_date(spark.table(S_TBL("raw_oil")).filter(F.col("date") >= earliest_needed).toPandas())
holidays = to_date(spark.table(S_TBL("raw_holidays_events")).toPandas())
transactions = to_date(
    spark.table(S_TBL("raw_transactions")).filter(F.col("date") >= earliest_needed).toPandas()
)

try:
    future_promos = to_date(
        spark.table(S_TBL("raw_test")).select("date", "store_nbr", "family", "onpromotion").toPandas()
    )
except Exception:
    future_promos = None

vocab = spec["vocab"]  # category codes frozen at training time (unknown categories -> -1)
new_fams = sorted(set(source["family"].astype(str)) - set(vocab["family"].keys()))
if new_fams:
    print(f"Warning: families not seen in training are encoded as unknown (-1): {new_fams}")

REFS = dict(stores=stores, oil=oil, holidays=holidays, transactions=transactions, vocab=vocab)
SERIES = source[KEYS].drop_duplicates()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Forecast for one cutoff
# MAGIC Only data on or before the cutoff is visible: `sales`, `oil`, and `transactions` strictly after the cutoff are masked via `cutoff=cutoff` before features are built. Promotions for the next 16 days come from Silver or Kaggle's `test.csv`.

# COMMAND ----------

def forecast_from(cutoff):
    start = cutoff - pd.Timedelta(days=LOOKBACK_DAYS)
    end = cutoff + pd.Timedelta(days=HORIZON)
    days = pd.date_range(start, end, freq="D")

    frame = (
        SERIES.assign(_k=1)
        .merge(pd.DataFrame({"date": days, "_k": 1}), on="_k")
        .drop(columns="_k")
        .merge(source, on=KEYS + ["date"], how="left")
    )
    if future_promos is not None:
        fp = future_promos.rename(columns={"onpromotion": "_fp"})
        frame = frame.merge(fp, on=KEYS + ["date"], how="left")
        frame["onpromotion"] = frame["onpromotion"].fillna(frame["_fp"])
        frame = frame.drop(columns="_fp")

    frame["onpromotion"] = frame["onpromotion"].fillna(0.0)
    frame.loc[frame["date"] > cutoff, "sales"] = np.nan

    # Strictly masks sales, oil, AND transactions after cutoff
    feats = build_features(frame, **REFS, cutoff=cutoff)
    target = feats[(feats["date"] > cutoff) & (feats["date"] <= end)].copy()
    raw = np.asarray(model.predict(target[MODEL_FEATURES])).ravel()
    pred = apply_dead_rule(target, np.expm1(np.clip(raw, 0, None)), frame, cutoff)

    out = target[KEYS + ["date", "onpromotion"]].rename(columns={"date": "target_date"})
    out.insert(0, "forecast_date", cutoff)
    out["horizon_day"] = (out["target_date"] - cutoff).dt.days.astype("int64")
    out["predicted_sales"] = pred
    out["model_version"] = MODEL_VERSION
    out["model_run_id"] = MODEL_RUN_ID
    out["run_mode"] = RUN_MODE
    out["scored_at"] = pd.Timestamp.now(tz="UTC").tz_localize(None)
    return out.reset_index(drop=True)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Upsert into Gold with Delta MERGE (Insert-Only Audit Trail)

# COMMAND ----------

def merge_forecasts(out):
    target = G_TBL("gold_forecasts")
    staged = spark.createDataFrame(out)
    if not spark.catalog.tableExists(target):
        staged.write.format("delta").saveAsTable(target)
        return
    staged.createOrReplaceTempView("staged_forecasts")
    spark.sql(f"""
        MERGE INTO {target} t
        USING staged_forecasts s
        ON  t.forecast_date = s.forecast_date
        AND t.target_date   = s.target_date
        AND t.store_nbr     = s.store_nbr
        AND t.family        = s.family
        AND t.model_version = s.model_version
        WHEN NOT MATCHED THEN INSERT *  -- insert-only: issued forecasts never change
    """)


for c in cutoffs:
    out = forecast_from(c)
    merge_forecasts(out)
    print(f"cutoff {c.date()}: {len(out):,} forecasts for {out.target_date.min().date()} → {out.target_date.max().date()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Predicted vs. Actual (100% Distributed PySpark SQL)
# MAGIC Joins every forecast in `gold.gold_forecasts` to arrived actual sales in `silver` directly in Spark (no `.toPandas()` bottleneck), writing both row-level BI detail (`gold_forecast_vs_actual_detail`) and horizon-level metrics (`gold_forecast_accuracy`: `rmsle`, `mae`, `rmse`, `wape`, `bias_pct`).

# COMMAND ----------

fc_sdf = (
    spark.table(G_TBL("gold_forecasts"))
    .withColumn("forecast_date", F.to_date("forecast_date"))
    .withColumn("target_date", F.to_date("target_date"))
)

actuals_sdf = (
    spark.table(S_TBL(SOURCE))
    .filter(F.col("sales").isNotNull())
    .select(
        F.to_date("date").alias("target_date"),
        "store_nbr",
        "family",
        F.col("sales").cast("double").alias("actual_sales"),
    )
)

# Distributed duplicate check on Silver actuals
dup_actuals = (
    actuals_sdf.groupBy("target_date", "store_nbr", "family")
    .count()
    .filter(F.col("count") > 1)
    .limit(1)
    .count()
)
assert dup_actuals == 0, "Silver source table has duplicate (date, store_nbr, family) rows"

stores_sdf = spark.table(S_TBL("raw_stores")).select(
    "store_nbr", "city", "state", F.col("type").alias("store_type"), "cluster"
)

scored_sdf = (
    fc_sdf.join(actuals_sdf, on=["target_date", "store_nbr", "family"], how="inner")
    .join(stores_sdf, on="store_nbr", how="left")
    .withColumn("pred_clipped", F.greatest(F.col("predicted_sales").cast("double"), F.lit(0.0)))
    .withColumn("err", F.col("pred_clipped") - F.col("actual_sales"))
    .withColumn("abs_error", F.abs(F.col("err")))
    .withColumn("sq_error", F.pow(F.col("err"), 2))
    .withColumn("sq_log_error", F.pow(F.log1p(F.col("pred_clipped")) - F.log1p(F.col("actual_sales")), 2))
    .drop("pred_clipped")
)

if scored_sdf.limit(1).count() == 0:
    print("No forecasts have matching actuals yet — accuracy tables not updated.")
    dbutils.notebook.exit("no-actuals-yet")

# 1. Row-level detail table for BI dashboard store/city/family/promo slicing
(
    scored_sdf.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", True)
    .saveAsTable(G_TBL("gold_forecast_vs_actual_detail"))
)

# 2. Aggregated accuracy table matching forecast_metrics() definitions (RMSLE, MAE, RMSE, WAPE, bias_pct)
def spark_forecast_metrics(grouped_df):
    return (
        grouped_df.agg(
            F.count("*").cast("int").alias("rows"),
            F.sqrt(F.avg("sq_log_error")).alias("rmsle"),
            F.avg("abs_error").alias("mae"),
            F.sqrt(F.avg("sq_error")).alias("rmse"),
            F.sum("abs_error").alias("_sum_abs_err"),
            F.sum("err").alias("_sum_err"),
            F.sum("actual_sales").alias("total_actual"),
            F.sum("predicted_sales").alias("total_predicted"),
        )
        .withColumn(
            "wape",
            F.when(F.col("total_actual") > 0, F.col("_sum_abs_err") / F.col("total_actual")).otherwise(F.lit(None).cast("double")),
        )
        .withColumn(
            "bias_pct",
            F.when(F.col("total_actual") > 0, 100.0 * F.col("_sum_err") / F.col("total_actual")).otherwise(F.lit(None).cast("double")),
        )
        .drop("_sum_abs_err", "_sum_err")
    )

accuracy_sdf = spark_forecast_metrics(scored_sdf.groupBy("forecast_date", "horizon_day", "model_version"))

(
    accuracy_sdf.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", True)
    .saveAsTable(G_TBL("gold_forecast_accuracy"))
)

summary_sdf = (
    spark_forecast_metrics(scored_sdf.groupBy("horizon_day"))
    .drop("total_actual", "total_predicted")
    .orderBy("horizon_day")
)

overall = spark_forecast_metrics(scored_sdf.groupBy()).collect()[0]
fmt = lambda v, f: "n/a" if v is None else format(v, f)
print(
    f"Overall across {overall['rows']:,} scored forecasts: RMSLE {fmt(overall['rmsle'], '.4f')} | "
    f"WAPE {fmt(overall['wape'], '.1%')} | bias {fmt(overall['bias_pct'], '+.1f')}%"
)
display(summary_sdf)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Scheduling
# MAGIC In **Jobs & Pipelines → Create job**, add `03_batch_scoring` as a task that **depends on** the Data Engineering Silver refresh task, with parameters `catalog=final_sales_project_group_2`, `silver_schema=silver`, `gold_schema=gold`, `run_mode=daily`, and `source_table=sales_daily_grid` on a daily schedule.