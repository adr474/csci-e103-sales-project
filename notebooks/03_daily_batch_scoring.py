# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 03 — Daily Batch Scoring & Distributed Gold Evaluation (`dev_pruthvi`)
# MAGIC Loads `models:/final_sales_project_group_2.dev_pruthvi.sales_forecaster@champion` and writes `gold_forecasts`, `gold_forecast_vs_actual_detail`, and `gold_forecast_accuracy` into `dev_pruthvi`.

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

import json
import mlflow
from mlflow.tracking import MlflowClient
from pyspark.sql import functions as F

dbutils.widgets.text("catalog", "final_sales_project_group_2", "Catalog")
dbutils.widgets.text("silver_schema", "dev_pruthvi", "Silver / Input Schema")
dbutils.widgets.text("gold_schema", "dev_pruthvi", "Gold / Output Schema")
dbutils.widgets.text("source_table", "sales_daily_grid", "Silver source table")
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

MODEL_NAME = f"{CATALOG}.{GOLD_SCHEMA}.sales_forecaster"
S_TBL = lambda name: f"{CATALOG}.{SILVER_SCHEMA}.{name}"
G_TBL = lambda name: f"{CATALOG}.{GOLD_SCHEMA}.{name}"

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()
mv = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
MODEL_VERSION = str(mv.version)

spec_local_path = mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="feature_spec.json")
with open(spec_local_path, "r") as f:
    feature_spec = json.load(f)

VOCAB = feature_spec["vocab"]
MODEL_FEATURES = feature_spec["features"]
print(f"Loaded {MODEL_NAME} v{MODEL_VERSION} (@{ALIAS}) with locked MLflow vocab ({len(MODEL_FEATURES)} features).")

# COMMAND ----------

LOOKBACK_DAYS = 400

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

REFS = dict(stores=stores, oil=oil, holidays=holidays, transactions=transactions, vocab=VOCAB)
SERIES = source[KEYS].drop_duplicates()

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

    feats = build_features(frame, **REFS, cutoff=cutoff)
    target = feats[(feats["date"] > cutoff) & (feats["date"] <= end)].copy()

    raw = np.asarray(model.predict(target[MODEL_FEATURES])).ravel()
    pred = apply_dead_rule(target, np.expm1(np.clip(raw, 0, None)), frame, cutoff)

    out = target[KEYS + ["date", "onpromotion"]].rename(columns={"date": "target_date"})
    out.insert(0, "forecast_date", cutoff)
    out["horizon_day"] = (out["target_date"] - cutoff).dt.days.astype("int64")
    out["predicted_sales"] = pred
    out["model_version"] = MODEL_VERSION
    out["scored_at"] = pd.Timestamp.now(tz="UTC").tz_localize(None)
    return out.reset_index(drop=True)


def merge_forecasts(out):
    target_tbl = G_TBL("gold_forecasts")
    staged = spark.createDataFrame(out)
    if not spark.catalog.tableExists(target_tbl):
        staged.write.format("delta").saveAsTable(target_tbl)
        return
    staged.createOrReplaceTempView("staged_forecasts")
    spark.sql(f"""
        MERGE INTO {target_tbl} t
        USING staged_forecasts s
        ON  t.forecast_date = s.forecast_date
        AND t.target_date   = s.target_date
        AND t.store_nbr     = s.store_nbr
        AND t.family        = s.family
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
    """)


for c in cutoffs:
    out = forecast_from(c)
    merge_forecasts(out)
    print(f"Cutoff {c.date()}: merged {len(out):,} forecasts ({out.target_date.min().date()} -> {out.target_date.max().date()})")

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

stores_sdf = spark.table(S_TBL("raw_stores")).select("store_nbr", "city", "state", F.col("type").alias("store_type"), "cluster")

scored_sdf = (
    fc_sdf.join(actuals_sdf, on=["target_date", "store_nbr", "family"], how="inner")
    .join(stores_sdf, on="store_nbr", how="left")
    .withColumn("residual", F.col("predicted_sales") - F.col("actual_sales"))
    .withColumn("abs_error", F.abs(F.col("residual")))
    .withColumn(
        "sq_log_error",
        F.pow(
            F.log1p(F.greatest(F.col("predicted_sales"), F.lit(0.0))) - F.log1p(F.col("actual_sales")),
            2,
        ),
    )
)

(
    scored_sdf.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", True)
    .saveAsTable(G_TBL("gold_forecast_vs_actual_detail"))
)

accuracy_sdf = (
    scored_sdf.groupBy("forecast_date", "horizon_day", "model_version")
    .agg(
        F.count("*").alias("rows"),
        F.sqrt(F.avg("sq_log_error")).alias("rmsle"),
        F.avg("abs_error").alias("mae"),
        F.sum("actual_sales").alias("total_actual"),
        F.sum("predicted_sales").alias("total_predicted"),
    )
    .withColumn(
        "bias_pct",
        F.when(F.col("total_actual") > 0, 100.0 * (F.col("total_predicted") / F.col("total_actual") - 1.0)).otherwise(F.lit(0.0)),
    )
)

(
    accuracy_sdf.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", True)
    .saveAsTable(G_TBL("gold_forecast_accuracy"))
)

horizon_summary_sdf = (
    scored_sdf.groupBy("horizon_day")
    .agg(
        F.count("*").alias("forecasts_scored"),
        F.round(F.sqrt(F.avg("sq_log_error")), 4).alias("rmsle"),
        F.round(F.avg("abs_error"), 2).alias("mae"),
    )
    .orderBy("horizon_day")
)

overall = scored_sdf.agg(
    F.count("*").alias("n"),
    F.round(F.sqrt(F.avg("sq_log_error")), 4).alias("overall_rmsle"),
).collect()[0]

print(f"Overall Distributed Spark RMSLE across {overall['n']:,} scored forecasts in {CATALOG}.{GOLD_SCHEMA}: {overall['overall_rmsle']}")
display(horizon_summary_sdf)