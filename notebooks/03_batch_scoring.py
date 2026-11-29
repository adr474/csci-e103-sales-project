# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 03 — Daily Batch Scoring (Model in the Pipeline)
# MAGIC **CSCI E-103 Final Project, Group 2 — Data Science track**
# MAGIC
# MAGIC Loads the production model from Unity Catalog by alias (`models:/…sales_forecaster@champion`), forecasts the next 16 days from a cutoff date, and **MERGEs** the forecasts into a Gold Delta table. It then joins forecasts to actuals as they arrive to measure accuracy.
# MAGIC
# MAGIC | Output table | Grain | Used by |
# MAGIC |---|---|---|
# MAGIC | `gold_forecasts` | forecast_date × target_date × store × family | dashboard: forecast vs. actual |
# MAGIC | `gold_forecast_accuracy` | forecast_date × horizon_day | dashboard: model accuracy over time |
# MAGIC
# MAGIC **Run modes**
# MAGIC - `daily`: one cutoff (the latest date with actual sales, or `cutoff_date`). This is the task to add to the daily Databricks Job right after the Silver refresh.
# MAGIC - `replay`: the incremental simulation. Steps through each day of the holdout window as if data arrived daily, re-forecasting each morning and scoring yesterday's forecasts against new actuals.
# MAGIC
# MAGIC Re-running is safe: forecasts are **insert-only**, keyed by cutoff × target date × store × family × model version. A re-run adds nothing and never changes a forecast that was already issued, and promoting a new model never overwrites an earlier version's forecasts.

# COMMAND ----------

# MAGIC %pip install lightgbm --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_feature_lib

# COMMAND ----------

dbutils.widgets.text("catalog", "final_sales_project_group_2", "Catalog")
dbutils.widgets.text("schema", "dev_felicia", "Schema")
dbutils.widgets.text("source_table", "sales_daily_grid", "Source table (date, store_nbr, family, sales, onpromotion)")
dbutils.widgets.dropdown("run_mode", "replay", ["replay", "daily"], "Run mode")
dbutils.widgets.text("cutoff_date", "", "Cutoff date (daily mode; blank = latest actuals)")
dbutils.widgets.text("replay_days", "16", "Days to replay (replay mode)")
dbutils.widgets.text("model_alias", "champion", "Model alias")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
SOURCE = dbutils.widgets.get("source_table")
RUN_MODE = dbutils.widgets.get("run_mode")
CUTOFF = dbutils.widgets.get("cutoff_date").strip()
REPLAY_DAYS = int(dbutils.widgets.get("replay_days"))
ALIAS = dbutils.widgets.get("model_alias")

MODEL_NAME = f"{CATALOG}.{SCHEMA}.sales_forecaster"
T = lambda name: name if "." in name else f"{CATALOG}.{SCHEMA}.{name}"  # qualified names used as given

# COMMAND ----------

import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()
from mlflow.artifacts import load_dict

# Resolve the alias once, then load that exact version and the feature spec saved with it
mv = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
MODEL_VERSION, MODEL_RUN_ID = str(mv.version), mv.run_id
model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{MODEL_VERSION}")
spec = load_dict(f"runs:/{MODEL_RUN_ID}/feature_spec.json")  # spec saved with this version
assert spec["features"] == FEATURES, "Feature list differs from the one this model was trained with"
print(f"Loaded {MODEL_NAME} v{MODEL_VERSION} (@{ALIAS}, run {MODEL_RUN_ID[:8]})")

def load(name):
    return to_date(spark.table(T(name)).toPandas())

source = load(SOURCE)[["date", "store_nbr", "family", "sales", "onpromotion"]]
stores, oil = load("raw_stores"), load("raw_oil")
holidays, transactions = load("raw_holidays_events"), load("raw_transactions")
try:
    future_promos = load("raw_test")[["date", "store_nbr", "family", "onpromotion"]]
except Exception:
    future_promos = None
vocab = spec["vocab"]  # codes frozen at training time  # category codes frozen at training time (unknown categories -> -1)
new_fams = sorted(set(source["family"]) - set(vocab["family"]))
if new_fams:
    print(f"Warning: families not seen in training are encoded as unknown: {new_fams}")
REFS = dict(stores=stores, oil=oil, holidays=holidays, transactions=transactions, vocab=vocab)
SERIES = source[KEYS].drop_duplicates()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Forecast for one cutoff
# MAGIC Only data on or before the cutoff is visible: sales after the cutoff are blanked before features are built. Promotions for the next 16 days come from the source or Kaggle's `test.csv`, since retailers plan promotions ahead.

# COMMAND ----------

LOOKBACK_DAYS = 400  # covers lag_364 + rolling windows


def forecast_from(cutoff):
    start = cutoff - pd.Timedelta(days=LOOKBACK_DAYS)
    end = cutoff + pd.Timedelta(days=HORIZON)
    days = pd.date_range(start, end, freq="D")
    frame = (SERIES.assign(_k=1).merge(pd.DataFrame({"date": days, "_k": 1}), on="_k").drop(columns="_k")
             .merge(source, on=KEYS + ["date"], how="left"))
    if future_promos is not None:
        fp = future_promos.rename(columns={"onpromotion": "_fp"})
        frame = frame.merge(fp, on=KEYS + ["date"], how="left")
        frame["onpromotion"] = frame["onpromotion"].fillna(frame["_fp"])
        frame = frame.drop(columns="_fp")
    frame["onpromotion"] = frame["onpromotion"].fillna(0)
    frame.loc[frame["date"] > cutoff, "sales"] = np.nan          # the future is unknown

    feats = build_features(frame, **REFS)
    target = feats[(feats["date"] > cutoff) & (feats["date"] <= end)].copy()
    raw = np.asarray(model.predict(target[FEATURES])).ravel()
    pred = apply_dead_rule(target, np.expm1(np.clip(raw, 0, None)), frame, cutoff)

    out = target[KEYS + ["date"]].rename(columns={"date": "target_date"})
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
# MAGIC ## Upsert into Gold with Delta MERGE

# COMMAND ----------

def merge_forecasts(out):
    target = T("gold_forecasts")
    staged = spark.createDataFrame(out)
    if not spark.catalog.tableExists(target):
        staged.write.saveAsTable(target)
        return
    staged.createOrReplaceTempView("staged_forecasts")
    spark.sql(f"""
        MERGE INTO {target} t
        USING staged_forecasts s
        ON  t.forecast_date = s.forecast_date AND t.target_date = s.target_date
        AND t.store_nbr = s.store_nbr AND t.family = s.family
        AND t.model_version = s.model_version
        WHEN NOT MATCHED THEN INSERT *  -- insert-only: issued forecasts never change
    """)

# COMMAND ----------

last_actual = source.loc[source["sales"].notna(), "date"].max()
if RUN_MODE == "daily":
    cutoffs = [pd.Timestamp(CUTOFF) if CUTOFF else last_actual]
else:  # replay the holdout window one day at a time, starting from the training cutoff
    cutoffs = [VAL_END + pd.Timedelta(days=i) for i in range(REPLAY_DAYS)]

for c in cutoffs:
    out = forecast_from(c)
    merge_forecasts(out)
    print(f"cutoff {c.date()}: {len(out):,} forecasts for {out.target_date.min().date()} → {out.target_date.max().date()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Predicted vs. actual
# MAGIC Joins every forecast to actual sales where they have arrived. Rows without actuals yet (future days) are kept out until their data lands, so accuracy fills in day by day.

# COMMAND ----------

fc = to_date(spark.table(T("gold_forecasts")).toPandas())
fc["forecast_date"] = pd.to_datetime(fc["forecast_date"])
fc["target_date"] = pd.to_datetime(fc["target_date"])
actuals = source[source["sales"].notna()].rename(columns={"date": "target_date", "sales": "actual_sales"})
scored = fc.merge(actuals[KEYS + ["target_date", "actual_sales"]], on=KEYS + ["target_date"], how="inner")
# Guard against duplicate actuals and the no-actuals-yet case
assert not actuals.duplicated(KEYS + ["target_date"]).any(), "Source has duplicate (date, store, family) rows"

if scored.empty:
    print("No forecasts have matching actuals yet — accuracy table not updated.")
    dbutils.notebook.exit("no-actuals-yet")

accuracy = (scored.groupby(["forecast_date", "horizon_day", "model_version"])
            .apply(lambda d: pd.Series({**forecast_metrics(d["actual_sales"], d["predicted_sales"]),
                                        "total_actual": d["actual_sales"].sum(),
                                        "total_predicted": d["predicted_sales"].sum()}))
            .reset_index())
accuracy["rows"] = accuracy["rows"].astype(int)
metric_cols = ["rmsle", "mae", "rmse", "wape", "bias_pct", "total_actual", "total_predicted"]
accuracy[metric_cols] = accuracy[metric_cols].astype(float)  # None -> NaN for Spark

(spark.createDataFrame(accuracy)
    .write.mode("overwrite").option("overwriteSchema", True)
    .saveAsTable(T("gold_forecast_accuracy")))

summary = (scored.groupby("horizon_day")
           .apply(lambda d: pd.Series(forecast_metrics(d["actual_sales"], d["predicted_sales"])))
           .reset_index())
summary["rows"] = summary["rows"].astype(int)
overall = forecast_metrics(scored["actual_sales"], scored["predicted_sales"])
fmt = lambda v, f: "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, f)
print(f"Overall across {overall['rows']:,} scored forecasts: RMSLE {fmt(overall['rmsle'], '.4f')} | "
      f"WAPE {fmt(overall['wape'], '.1%')} | bias {fmt(overall['bias_pct'], '+.1f')}%")
display(summary)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Scheduling
# MAGIC In **Jobs & Pipelines → Create job**, add this notebook as a task that **depends on** the Data Engineering Silver/Gold task, with parameters `run_mode=daily` and `source_table=<shared Silver table>`, on a daily schedule. The dashboard reads `gold_forecasts` and `gold_forecast_accuracy`, so a scheduled dashboard refresh after the job picks up each day's forecasts.