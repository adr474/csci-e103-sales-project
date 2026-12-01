# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 02 — Train, Compare, Evaluate & Register Forecasting Model (`dev_pruthvi`)
# MAGIC Registers Unity Catalog model at `final_sales_project_group_2.dev_pruthvi.sales_forecaster` with Model Signature (input/output schema).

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

# DBTITLE 1,Configure widgets and load feature tables
import time
import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from pyspark.sql import functions as F
from sklearn.ensemble import RandomForestRegressor

dbutils.widgets.text("catalog", "cscie103_catalog", "Catalog")
dbutils.widgets.text("silver_schema", "dev_pruthvi", "Silver / Input Schema")
dbutils.widgets.text("gold_schema", "dev_pruthvi", "Gold / Output & Registry Schema")
dbutils.widgets.text("model_start", "2015-08-01", "First training date")

CATALOG = dbutils.widgets.get("catalog")
SILVER_SCHEMA = dbutils.widgets.get("silver_schema")
GOLD_SCHEMA = dbutils.widgets.get("gold_schema")
MODEL_START = pd.Timestamp(dbutils.widgets.get("model_start"))
MODEL_NAME = f"{CATALOG}.{GOLD_SCHEMA}.sales_forecaster"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{GOLD_SCHEMA}")

MIN_GRID_DATE = str((MODEL_START - pd.Timedelta(days=400)).date())

grid = to_date(
    spark.table(f"{CATALOG}.{SILVER_SCHEMA}.sales_daily_grid")
    .filter(F.col("date") >= MIN_GRID_DATE)
    .toPandas()
)
stores = to_date(spark.table(f"{CATALOG}.{SILVER_SCHEMA}.raw_stores").toPandas())
oil = to_date(spark.table(f"{CATALOG}.{SILVER_SCHEMA}.raw_oil").toPandas())
holidays = to_date(spark.table(f"{CATALOG}.{SILVER_SCHEMA}.raw_holidays_events").toPandas())
transactions = to_date(spark.table(f"{CATALOG}.{SILVER_SCHEMA}.raw_transactions").toPandas())

vocab = make_vocab(stores, grid["family"].unique())
REFS = dict(stores=stores, oil=oil, holidays=holidays, transactions=transactions, vocab=vocab)
print(f"Loaded {len(grid):,} grid rows from {CATALOG}.{SILVER_SCHEMA} | Registering model to: {MODEL_NAME}")

# COMMAND ----------

feats = build_features(grid, **REFS)

first_sale_sdf = (
    spark.table(f"{CATALOG}.{SILVER_SCHEMA}.sales_daily_grid")
    .filter(F.col("sales") > 0)
    .groupBy("store_nbr", "family")
    .agg(F.min("date").alias("first_sale"))
    .toPandas()
)
first_sale_sdf["first_sale"] = pd.to_datetime(first_sale_sdf["first_sale"])

feats = feats.merge(first_sale_sdf, on=KEYS, how="left")
usable = (feats["date"] >= MODEL_START) & feats["sales"].notna() & (feats["date"] >= feats["first_sale"])

in_window = lambda a, b: (feats["date"] >= a) & (feats["date"] <= b)
tr = feats[usable & (feats["date"] <= TRAIN_END)]
va = feats[usable & in_window(VAL_START, VAL_END)]
va_all = feats[in_window(VAL_START, VAL_END)]
te = feats[in_window(TEST_START, TEST_END)]
print(f"{len(FEATURES)} features | train: {len(tr):,} | val: {len(va_all):,} | test: {len(te):,}")

# COMMAND ----------

# Full End-to-End Leakage Unit Test (masks sales, oil, AND transactions after VAL_END)
series_all = grid[KEYS].drop_duplicates()
g_sample = grid.merge(series_all.sample(n=min(25, len(series_all)), random_state=7), on=KEYS)

f_unmasked = build_features(g_sample, **REFS)
f_cutoff_masked = build_features(g_sample, **REFS, cutoff=VAL_END)

a = f_unmasked[(f_unmasked["date"] >= TEST_START) & (f_unmasked["date"] <= TEST_END)][FEATURES].reset_index(drop=True)
b = f_cutoff_masked[(f_cutoff_masked["date"] >= TEST_START) & (f_cutoff_masked["date"] <= TEST_END)][FEATURES].reset_index(drop=True)

leaks = [c for c in FEATURES if not np.allclose(a[c].astype(float), b[c].astype(float), equal_nan=True)]
assert not leaks, f"Leakage detected in features: {leaks}"
print("Leakage check PASSED: sales, oil, and transaction features strictly respect the cutoff date!")

# COMMAND ----------

# Benchmark ML Comparison: Random Forest Baseline
mlflow.set_registry_uri("databricks-uc")

tr_rf = tr.sample(frac=0.15, random_state=42)
t0 = time.time()
rf_model = RandomForestRegressor(n_estimators=40, max_depth=12, n_jobs=-1, random_state=42)
rf_model.fit(tr_rf[FEATURES].fillna(-1), np.log1p(tr_rf["sales"]))
rf_seconds = time.time() - t0

rf_va_pred = apply_dead_rule(
    va_all,
    np.expm1(np.clip(rf_model.predict(va_all[FEATURES].fillna(-1)), 0, None)),
    grid,
    TRAIN_END,
)
rf_val_rmsle = rmsle(va_all["sales"], rf_va_pred)

with mlflow.start_run(run_name="rf_baseline_benchmark"):
    mlflow.set_tags({"project": "csci-e103-group-2", "track": "data-science", "model_family": "random-forest", "schema": GOLD_SCHEMA})
    mlflow.log_params({"n_estimators": 40, "max_depth": 12, "sample_frac": 0.15, "n_train_rows": len(tr_rf)})
    mlflow.log_metrics({"val_rmsle": rf_val_rmsle, "train_time_sec": round(rf_seconds, 2)})

print(f"Random Forest (15% sample) -> Val RMSLE: {rf_val_rmsle:.4f} | Train time: {rf_seconds:.1f}s")

# COMMAND ----------

# Train Global LightGBM -> Refit -> Evaluate
PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 255,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbosity": -1,
    "seed": 42,
}


def to_ds(df, ref=None):
    return lgb.Dataset(
        df[FEATURES],
        label=np.log1p(df["sales"]),
        categorical_feature=CATEGORICAL,
        reference=ref,
        free_raw_data=False,
    )


def predict_sales(model, df, cutoff):
    p = np.expm1(np.clip(model.predict(df[FEATURES]), 0, None))
    return apply_dead_rule(df, p, grid, cutoff)


t0 = time.time()
dtr = to_ds(tr)
model = lgb.train(
    PARAMS,
    dtr,
    num_boost_round=3000,
    valid_sets=[dtr, to_ds(va, ref=dtr)],
    valid_names=["train", "val"],
    callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)],
)
lgb_train_seconds = time.time() - t0
best_iter = model.best_iteration
va_pred = predict_sales(model, va_all, TRAIN_END)

final = lgb.train(PARAMS, to_ds(pd.concat([tr, va])), num_boost_round=best_iter)
te_pred = predict_sales(final, te, VAL_END)

val_rmsle = rmsle(va_all["sales"], va_pred)
test_rmsle = rmsle(te["sales"], te_pred)
print(f"LightGBM (100% data) -> Val RMSLE: {val_rmsle:.4f} | Test RMSLE: {test_rmsle:.4f} | Rounds: {best_iter} | Time: {lgb_train_seconds:.1f}s")

# COMMAND ----------

bl = to_date(spark.table(f"{CATALOG}.{GOLD_SCHEMA}.baseline_forecasts").toPandas())
BASELINES = ["seasonal_naive_364", "ma7_flat", "dow_mean_28"]
rows = []
for split_name, df_, pred in [("val", va_all, va_pred), ("test", te, te_pred)]:
    rows.append({"model": "lgbm_global", "split": split_name, "rmsle": rmsle(df_["sales"], pred)})
    b = bl[bl["split"] == split_name]
    rows += [{"model": c, "split": split_name, "rmsle": rmsle(b["sales"], b[c])} for c in BASELINES]
rows.append({"model": "rf_sample_baseline", "split": "val", "rmsle": rf_val_rmsle})

comparison = (
    pd.DataFrame(rows)
    .pivot(index="model", columns="split", values="rmsle")
    .sort_values("val")
    .reset_index()
)
best_baseline_val = comparison[comparison["model"] != "lgbm_global"]["val"].min()
display(comparison)

te_out = te[KEYS + ["date", "sales"]].assign(pred=te_pred)
fam = (
    te_out.dropna(subset=["sales"])
    .groupby("family")
    .apply(
        lambda d: pd.Series({
            "rmsle": rmsle(d["sales"], d["pred"]),
            "actual_total": d["sales"].sum(),
            "pred_total": d["pred"].sum(),
        })
    )
    .sort_values("rmsle", ascending=False)
    .reset_index()
)

imp = (
    pd.DataFrame({"feature": FEATURES, "gain": final.feature_importance("gain")})
    .sort_values("gain", ascending=False)
    .reset_index(drop=True)
)
imp["gain_share"] = imp["gain"] / imp["gain"].sum()

# COMMAND ----------

client = MlflowClient()

with mlflow.start_run(run_name="lgbm_global") as run:
    mlflow.set_tags({"project": "csci-e103-group-2", "track": "data-science", "model_family": "lightgbm-global", "schema": GOLD_SCHEMA})
    mlflow.log_params({
        **PARAMS,
        "best_iteration": best_iter,
        "model_start": str(MODEL_START.date()),
        "train_end": str(TRAIN_END.date()),
        "val_window": f"{VAL_START.date()}..{VAL_END.date()}",
        "test_window": f"{TEST_START.date()}..{TEST_END.date()}",
        "horizon": HORIZON,
        "n_features": len(FEATURES),
        "n_train_rows": len(tr),
    })
    mlflow.log_metrics({
        "val_rmsle": val_rmsle,
        "test_rmsle": test_rmsle,
        "rf_val_rmsle": rf_val_rmsle,
        "best_baseline_val_rmsle": best_baseline_val,
        "train_time_sec": round(lgb_train_seconds, 2),
        "val_improvement_vs_baseline_pct": 100 * (1 - val_rmsle / best_baseline_val),
    })
    mlflow.log_table(comparison, "eval/model_vs_baselines.json")
    mlflow.log_table(fam, "eval/per_family_test_errors.json")
    mlflow.log_table(imp, "eval/feature_importance.json")
    mlflow.log_dict({"features": FEATURES, "categorical": CATEGORICAL, "vocab": vocab}, "feature_spec.json")

    X_example = te[FEATURES].head(20)
    info = mlflow.lightgbm.log_model(
        final,
        artifact_path="model",
        signature=infer_signature(X_example, final.predict(X_example)),
        input_example=X_example.head(5),
        registered_model_name=MODEL_NAME,
    )

new_version = str(info.registered_model_version)
client.set_model_version_tag(MODEL_NAME, new_version, "val_rmsle", f"{val_rmsle:.4f}")
client.set_model_version_tag(MODEL_NAME, new_version, "test_rmsle", f"{test_rmsle:.4f}")
client.set_model_version_tag(MODEL_NAME, new_version, "beats_baseline", str(val_rmsle < best_baseline_val))

try:
    champ = client.get_model_version_by_alias(MODEL_NAME, "champion")
    champ_val_rmsle = client.get_run(champ.run_id).data.metrics.get("val_rmsle", np.inf)
except Exception:
    champ, champ_val_rmsle = None, np.inf

if val_rmsle < champ_val_rmsle:
    client.set_registered_model_alias(MODEL_NAME, "champion", new_version)
    decision = f"Version {new_version} promoted to @champion in {MODEL_NAME} (val RMSLE {val_rmsle:.4f} vs {champ_val_rmsle:.4f})"
else:
    client.set_registered_model_alias(MODEL_NAME, "challenger", new_version)
    decision = f"Version {new_version} set as @challenger; kept @champion v{champ.version} ({champ_val_rmsle:.4f} <= {val_rmsle:.4f})"

client.update_registered_model(
    MODEL_NAME,
    description=(
        "Global LightGBM daily sales forecaster (store x family), 16-day horizon, trained on log1p(sales). "
        "Promoted via Validation RMSLE and scored daily by Notebook 03 via @champion."
    ),
)
print(decision)

# COMMAND ----------

forecasts = pd.concat(
    [va_all[KEYS + ["date", "sales"]].assign(pred=va_pred, split="val"), te_out.assign(split="test")],
    ignore_index=True,
)
forecasts["model_version"] = new_version
(
    spark.createDataFrame(forecasts)
    .write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", True)
    .saveAsTable(f"{CATALOG}.{GOLD_SCHEMA}.forecasts_lgbm_eval")
)
print(f"Wrote {len(forecasts):,} evaluation rows to {CATALOG}.{GOLD_SCHEMA}.forecasts_lgbm_eval")