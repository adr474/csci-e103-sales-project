# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 02 — Train, Compare, Evaluate & Register the Forecasting Model
# MAGIC **CSCI E-103 Final Project, Group 2 — Data Science track**
# MAGIC
# MAGIC One **global LightGBM model** across all store × family series, trained on `log1p(sales)` (so the training loss is RMSLE, the Kaggle metric), reading from **`silver`** and registering/writing outputs to **`gold`** (`final_sales_project_group_2.gold.sales_forecaster`).
# MAGIC
# MAGIC **MLflow lifecycle covered here**
# MAGIC 1. **Track & Compare:** logs a `RandomForestRegressor` ML benchmark alongside `lgbm_global` and 3 statistical baselines (`RMSLE`, `MAE`, `RMSE`, `WAPE`, `bias_pct`, and `train_time_sec`).
# MAGIC 2. **Register:** registers in Unity Catalog (`gold.sales_forecaster`) with signature, input example, and reload reproducibility check.
# MAGIC 3. **Promote (validation-gated):** promotes to `@champion` strictly when validation RMSLE beats both the best baseline and any existing `@champion`.
# MAGIC 4. **Serve:** `03_batch_scoring` loads `models:/final_sales_project_group_2.gold.sales_forecaster@champion` for daily batch scoring.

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

import time
import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import mlflow.pyfunc
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from pyspark.sql import functions as F
from sklearn.ensemble import RandomForestRegressor

dbutils.widgets.text("catalog", "final_sales_project_group_2", "Catalog")
dbutils.widgets.text("silver_schema", "silver", "Silver / Input Schema")
dbutils.widgets.text("gold_schema", "gold", "Gold / Output & Registry Schema")
dbutils.widgets.text("model_start", "2015-08-01", "First training date")
dbutils.widgets.text("experiment", "", "MLflow experiment path (blank = /Users/<you>/csci_e103_sales_forecasting)")

CATALOG = dbutils.widgets.get("catalog")
SILVER_SCHEMA = dbutils.widgets.get("silver_schema")
GOLD_SCHEMA = dbutils.widgets.get("gold_schema")
MODEL_START = pd.Timestamp(dbutils.widgets.get("model_start"))
MODEL_NAME = f"{CATALOG}.{GOLD_SCHEMA}.sales_forecaster"
EXPERIMENT = (
    dbutils.widgets.get("experiment").strip()
    or f"/Users/{spark.sql('SELECT current_user()').first()[0]}/csci_e103_sales_forecasting"
)

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SILVER_SCHEMA}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{GOLD_SCHEMA}")

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(EXPERIMENT)

S_TBL = lambda name: name if "." in name else f"{CATALOG}.{SILVER_SCHEMA}.{name}"
G_TBL = lambda name: name if "." in name else f"{CATALOG}.{GOLD_SCHEMA}.{name}"

# Read only from MODEL_START - 400 days onward (populates lag_364 + rolling windows while saving RAM)
MIN_GRID_DATE = str((MODEL_START - pd.Timedelta(days=400)).date())

grid = to_date(
    spark.table(S_TBL("sales_daily_grid"))
    .filter(F.col("date") >= MIN_GRID_DATE)
    .toPandas()
)
stores = to_date(spark.table(S_TBL("raw_stores")).toPandas())
oil = to_date(spark.table(S_TBL("raw_oil")).toPandas())
holidays = to_date(spark.table(S_TBL("raw_holidays_events")).toPandas())
transactions = to_date(spark.table(S_TBL("raw_transactions")).toPandas())

vocab = make_vocab(stores, grid["family"].unique())
REFS = dict(stores=stores, oil=oil, holidays=holidays, transactions=transactions, vocab=vocab)
print(f"Loaded {len(grid):,} grid rows from {CATALOG}.{SILVER_SCHEMA} | Model target: {MODEL_NAME}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Build features and training rows
# MAGIC - Training starts at `model_start` (default Aug 2015) so the 364-day lag exists.
# MAGIC - True `first_sale` date is computed across full Silver history in Spark so pre-launch zeros are dropped accurately.
# MAGIC - Scoring sets keep **every** series so scores are comparable with the baselines.

# COMMAND ----------

feats = build_features(grid, **REFS)

first_sale_sdf = (
    spark.table(S_TBL("sales_daily_grid"))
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
va = feats[usable & in_window(VAL_START, VAL_END)]          # early stopping
va_all = feats[in_window(VAL_START, VAL_END)]               # scoring
te = feats[in_window(TEST_START, TEST_END)]                 # scoring (never used for fitting choices)
print(f"{len(FEATURES)} features | train {len(tr):,} | val {len(va):,} | val scored {len(va_all):,} | test {len(te):,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Full End-to-End Leakage Check (`sales`, `oil`, and `transactions`)
# MAGIC Rebuild features for a sample of series with `cutoff = VAL_END` (masking all sales, oil prices, and store transactions after July 30). Test-window features must be identical.

# COMMAND ----------

series_all = grid[KEYS].drop_duplicates()
g_sample = grid.merge(series_all.sample(n=min(25, len(series_all)), random_state=7), on=KEYS)

f_unmasked = build_features(g_sample, **REFS)
f_cutoff_masked = build_features(g_sample, **REFS, cutoff=VAL_END)

a = f_unmasked[(f_unmasked["date"] >= TEST_START) & (f_unmasked["date"] <= TEST_END)][FEATURES].reset_index(drop=True)
b = f_cutoff_masked[(f_cutoff_masked["date"] >= TEST_START) & (f_cutoff_masked["date"] <= TEST_END)][FEATURES].reset_index(drop=True)

leaks = [c for c in FEATURES if not np.allclose(a[c].astype(float), b[c].astype(float), equal_nan=True)]
assert not leaks, f"Leakage detected in features: {leaks}"
print("Leakage check passed: sales, oil, and transaction features strictly use data on or before the cutoff.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Benchmark ML Comparison: Random Forest Baseline (Logged to Shared MLflow Experiment)

# COMMAND ----------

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
rf_val_m = forecast_metrics(va_all["sales"], rf_va_pred)
rf_val_rmsle = rf_val_m["rmsle"]

with mlflow.start_run(run_name="rf_baseline_benchmark"):
    mlflow.set_tags({"project": "csci-e103-group-2", "track": "data-science", "model_family": "random-forest", "schema": GOLD_SCHEMA})
    mlflow.log_params({"n_estimators": 40, "max_depth": 12, "sample_frac": 0.15, "n_train_rows": len(tr_rf)})
    mlflow.log_metrics({
        **{f"val_{k}": v for k, v in rf_val_m.items() if v is not None},
        "train_time_sec": round(rf_seconds, 2),
    })

print(f"Random Forest (15% sample) -> Val RMSLE: {rf_val_rmsle:.4f} | Train time: {rf_seconds:.1f}s")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Train Global LightGBM → Refit → Evaluate

# COMMAND ----------

PARAMS = {
    "objective": "regression",
    "metric": "rmse",   # RMSE on log1p(sales) == RMSLE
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


def predict(model, df, cutoff):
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
va_pred = predict(model, va_all, TRAIN_END)

# Refit on train + validation with the chosen rounds, then score the held-out test window
final = lgb.train(PARAMS, to_ds(pd.concat([tr, va])), num_boost_round=best_iter)
te_pred = predict(final, te, VAL_END)

val_m, test_m = forecast_metrics(va_all["sales"], va_pred), forecast_metrics(te["sales"], te_pred)
val_rmsle, test_rmsle = val_m["rmsle"], test_m["rmsle"]
display(pd.DataFrame([
    {"window": "validation (model fit through 07-14)", **val_m},
    {"window": "test (refit through 07-30)", **test_m},
]))
print(f"Validation RMSLE {val_rmsle:.4f} | Test RMSLE {test_rmsle:.4f} | rounds {best_iter} | time {lgb_train_seconds:.1f}s")

# COMMAND ----------

bl = to_date(spark.table(G_TBL("baseline_forecasts")).toPandas())
BASELINES = ["seasonal_naive_364", "ma7_flat", "dow_mean_28"]
rows = []
for split_name, df_, pred in [("val", va_all, va_pred), ("test", te, te_pred)]:
    b = df_[KEYS + ["date", "sales"]].merge(
        bl[bl["split"] == split_name][KEYS + ["date"] + BASELINES],
        on=KEYS + ["date"],
        how="left",
    )
    assert len(b) == len(df_), "baseline rows do not line up with model rows"
    rows.append({"model": "lgbm_global", "split": split_name, **forecast_metrics(df_["sales"], pred)})
    rows += [{"model": c, "split": split_name, **forecast_metrics(b["sales"], b[c].fillna(0))} for c in BASELINES]

rows.append({"model": "rf_sample_baseline", "split": "val", **rf_val_m})

metrics_long = pd.DataFrame(rows)
display(metrics_long)

comparison = (
    metrics_long.pivot(index="model", columns="split", values="rmsle")
    .sort_values("val")
    .reset_index()
)
stat_baseline_rows = comparison[comparison["model"].isin(BASELINES)]
best_baseline_val = comparison[comparison["model"] != "lgbm_global"]["val"].min()
best_baseline_test = stat_baseline_rows["test"].min()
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
display(fam)

imp = (
    pd.DataFrame({"feature": FEATURES, "gain": final.feature_importance("gain")})
    .sort_values("gain", ascending=False)
    .reset_index(drop=True)
)
imp["gain_share"] = imp["gain"] / imp["gain"].sum()
display(imp.head(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. MLflow: track, register, promote & verify reload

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
        "refit_end": str(VAL_END.date()),
        "lightgbm_version": lgb.__version__,
        "n_features": len(FEATURES),
        "n_train_rows": len(tr),
    })
    mlflow.log_metrics({
        **{f"val_{k}": v for k, v in val_m.items() if v is not None},
        **{f"test_{k}": v for k, v in test_m.items() if v is not None},
        "rf_val_rmsle": rf_val_rmsle,
        "train_time_sec": round(lgb_train_seconds, 2),
        "best_baseline_val_rmsle": best_baseline_val,
        "best_baseline_test_rmsle": best_baseline_test,
        "val_improvement_vs_baseline_pct": 100 * (1 - val_rmsle / best_baseline_val),
        "test_improvement_vs_baseline_pct": 100 * (1 - test_rmsle / best_baseline_test),
    })
    mlflow.log_table(comparison, "eval/model_vs_baselines.json")
    mlflow.log_table(metrics_long, "eval/all_metrics_model_and_baselines.json")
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
    run_id = run.info.run_id

new_version = str(info.registered_model_version)
for k, v in {
    "val_rmsle": f"{val_rmsle:.4f}",
    "test_rmsle": f"{test_rmsle:.4f}",
    "beats_baseline_on_val": str(val_rmsle < best_baseline_val),
    "fit_end": str(VAL_END.date()),
}.items():
    client.set_model_version_tag(MODEL_NAME, new_version, k, v)

# Champion / challenger promotion decided on VALIDATION only (the test window is reported only)
try:
    champ = client.get_model_version_by_alias(MODEL_NAME, "champion")
except Exception as e:
    msg = str(e).lower()
    if not any(k in msg for k in ("alias", "not found", "does not exist", "does_not_exist")):
        raise
    champ = None

champ_val = np.inf
if champ is not None:
    tag = (getattr(champ, "tags", None) or {}).get("val_rmsle")
    if tag is not None:
        champ_val = float(tag)
    else:
        try:
            champ_val = client.get_run(champ.run_id).data.metrics.get("val_rmsle", np.inf)
        except Exception as e:
            print(
                f"Champion v{champ.version}: training run unavailable ({type(e).__name__}); "
                "its validation score is unknown, so the new version only needs to beat the baseline."
            )

passes_gate = val_rmsle < best_baseline_val
if passes_gate and val_rmsle < champ_val:
    client.set_registered_model_alias(MODEL_NAME, "champion", new_version)
    decision = f"v{new_version} promoted to @champion in {MODEL_NAME} (val RMSLE {val_rmsle:.4f}; previous {champ_val:.4f}; baseline {best_baseline_val:.4f})"
else:
    client.set_registered_model_alias(MODEL_NAME, "challenger", new_version)
    reason = (
        "did not beat the best baseline on validation"
        if not passes_gate
        else f"champion v{champ.version} is better on validation ({champ_val:.4f})"
    )
    decision = f"v{new_version} set as @challenger: {reason}"

client.update_registered_model(
    MODEL_NAME,
    description=(
        "Global LightGBM daily sales forecaster (store x family), 16-day horizon, trained on log1p(sales). "
        "Metric: RMSLE. Scored daily by 03_batch_scoring via the @champion alias."
    ),
)
print(decision)

# Reload the exact registered version from Unity Catalog and confirm identical predictions
reloaded = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{new_version}")
X_check = te[FEATURES].head(2000)
reload_ok = bool(np.allclose(np.asarray(reloaded.predict(X_check)).ravel(), final.predict(X_check), atol=1e-6))
client.set_model_version_tag(MODEL_NAME, new_version, "reload_check", "passed" if reload_ok else "FAILED")
assert reload_ok, "Registered model does not reproduce in-memory predictions"
print(f"Reload check passed: v{new_version} from the registry reproduces the in-memory predictions.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Write validation/test forecasts (for the evaluation slides and dashboard)

# COMMAND ----------

forecasts = pd.concat([
    va_all[KEYS + ["date", "sales"]].assign(
        pred=va_pred,
        split="val",
        fit_end=str(TRAIN_END.date()),
        model_version=f"pre-refit (run {run_id[:8]})",
    ),
    te_out.assign(
        split="test",
        fit_end=str(VAL_END.date()),
        model_version=new_version,
    ),
], ignore_index=True)

(
    spark.createDataFrame(forecasts)
    .write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", True)
    .saveAsTable(G_TBL("forecasts_lgbm_eval"))
)
print(f"Wrote {len(forecasts):,} rows to {G_TBL('forecasts_lgbm_eval')}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. How we would improve the model (for the deck)
# MAGIC - **Shorter-lag models per horizon:** train separate models for days 1–7 that use lag-1 to lag-7 sales; the 16-day minimum lag is the main accuracy cost.
# MAGIC - **Hierarchical reconciliation:** keep store totals and family totals consistent.
# MAGIC - **Tuning:** Optuna or Databricks AutoML over learning rate, leaves and feature sets, tracked in MLflow.
# MAGIC - **More signals:** promotion depth, local events and store openings.
# MAGIC - **Monitoring:** alert when daily RMSLE from `gold.gold_forecast_accuracy` drifts above the baseline, then retrain and re-run champion/challenger.