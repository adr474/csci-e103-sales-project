# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Train, Evaluate & Register the Forecasting Model
# MAGIC **CSCI E-103 Final Project, Group 2 — Data Science track**
# MAGIC
# MAGIC One **global LightGBM model** across all store × family series, trained on `log1p(sales)` (so the training loss is RMSLE, the Kaggle metric).
# MAGIC
# MAGIC **MLflow lifecycle covered here**
# MAGIC 1. **Track:** parameters, data windows, metrics vs. baselines, feature importance, per-family errors and the category encoding are logged to the run.
# MAGIC 2. **Register:** the model is registered in Unity Catalog as a new version with a signature and input example.
# MAGIC 3. **Promote:** champion/challenger. The new version gets the `champion` alias only if it beats the current champion on the test window; otherwise it becomes `challenger`.
# MAGIC 4. **Serve:** notebook `03` loads `models:/<name>@champion` for daily batch scoring, so promoting a version changes production predictions with no code change.
# MAGIC
# MAGIC Windows: train ≤ 2017-07-14 · validation 2017-07-15 → 07-30 · test 2017-07-31 → 08-15.

# COMMAND ----------

# MAGIC %pip install lightgbm --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_feature_lib

# COMMAND ----------

dbutils.widgets.text("catalog", "final_sales_project_group_2", "Catalog")
dbutils.widgets.text("schema", "dev_felicia", "Dev schema")
dbutils.widgets.text("model_start", "2015-08-01", "First training date")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
MODEL_START = pd.Timestamp(dbutils.widgets.get("model_start"))
MODEL_NAME = f"{CATALOG}.{SCHEMA}.sales_forecaster"


def load(name):
    return to_date(spark.table(f"{CATALOG}.{SCHEMA}.{name}").toPandas())

grid = load("sales_daily_grid")
stores, oil = load("raw_stores"), load("raw_oil")
holidays, transactions = load("raw_holidays_events"), load("raw_transactions")
vocab = make_vocab(stores, grid["family"].unique())
REFS = dict(stores=stores, oil=oil, holidays=holidays, transactions=transactions, vocab=vocab)
print(f"grid {len(grid):,} rows | {grid[KEYS].drop_duplicates().shape[0]:,} series | model: {MODEL_NAME}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Build features and training rows
# MAGIC - Training starts at `model_start` (default Aug 2015) so the 364-day lag exists.
# MAGIC - Closed days (no sales recorded) are dropped.
# MAGIC - Each series' rows before its first non-zero sale are dropped (store/family not open yet).
# MAGIC - Scoring sets keep **every** series so scores are comparable with the baselines.

# COMMAND ----------

feats = build_features(grid, **REFS)
first_sale = grid[grid["sales"] > 0].groupby(KEYS)["date"].min().rename("first_sale").reset_index()
feats = feats.merge(first_sale, on=KEYS, how="left")
usable = (feats["date"] >= MODEL_START) & feats["sales"].notna() & (feats["date"] >= feats["first_sale"])

in_window = lambda a, b: (feats["date"] >= a) & (feats["date"] <= b)
tr = feats[usable & (feats["date"] <= TRAIN_END)]
va = feats[usable & in_window(VAL_START, VAL_END)]          # early stopping
va_all = feats[in_window(VAL_START, VAL_END)]               # scoring
te = feats[in_window(TEST_START, TEST_END)]                 # scoring (never used for fitting choices)
print(f"{len(FEATURES)} features | train {len(tr):,} | val {len(va):,} | val scored {len(va_all):,} | test {len(te):,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Leakage check
# MAGIC Rebuild features for a sample of series with **every sale from the test window onward blanked out**. Test-window features must be identical; any difference means a feature is peeking into the future.

# COMMAND ----------

series_all = grid[KEYS].drop_duplicates()
g_sample = grid.merge(series_all.sample(n=min(25, len(series_all)), random_state=7), on=KEYS)
g_masked = g_sample.copy()
g_masked.loc[g_masked["date"] >= TEST_START, "sales"] = np.nan

def test_rows(g):
    f = build_features(g, **REFS)
    return f[(f["date"] >= TEST_START) & (f["date"] <= TEST_END)][FEATURES].reset_index(drop=True)

a, b = test_rows(g_sample), test_rows(g_masked)
leaks = [c for c in FEATURES if not np.allclose(a[c].astype(float), b[c].astype(float), equal_nan=True)]
assert not leaks, f"Leakage detected in features: {leaks}"
print("Leakage check passed: test-window features use only data before the cutoff.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train → refit → evaluate

# COMMAND ----------

import lightgbm as lgb

PARAMS = {
    "objective": "regression", "metric": "rmse",   # RMSE on log1p(sales) == RMSLE
    "learning_rate": 0.05, "num_leaves": 255, "min_data_in_leaf": 100,
    "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
    "lambda_l2": 1.0, "verbosity": -1, "seed": 42,
}

def to_ds(df, ref=None):
    return lgb.Dataset(df[FEATURES], label=np.log1p(df["sales"]), categorical_feature=CATEGORICAL,
                       reference=ref, free_raw_data=False)

def predict(model, df, cutoff):
    p = np.expm1(np.clip(model.predict(df[FEATURES]), 0, None))
    return apply_dead_rule(df, p, grid, cutoff)

dtr = to_ds(tr)
model = lgb.train(PARAMS, dtr, num_boost_round=3000, valid_sets=[dtr, to_ds(va, ref=dtr)],
                  valid_names=["train", "val"], callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])
best_iter = model.best_iteration
va_pred = predict(model, va_all, TRAIN_END)

# Refit on train + validation with the chosen rounds, then score the untouched test window
final = lgb.train(PARAMS, to_ds(pd.concat([tr, va])), num_boost_round=best_iter)
te_pred = predict(final, te, VAL_END)

val_rmsle, test_rmsle = rmsle(va_all["sales"], va_pred), rmsle(te["sales"], te_pred)
print(f"Validation RMSLE {val_rmsle:.4f} | Test RMSLE {test_rmsle:.4f} | rounds {best_iter}")

# COMMAND ----------

bl = load("baseline_forecasts")
BASELINES = ["seasonal_naive_364", "ma7_flat", "dow_mean_28"]
rows = []
for split_name, df_, pred in [("val", va_all, va_pred), ("test", te, te_pred)]:
    rows.append({"model": "lgbm_global", "split": split_name, "rmsle": rmsle(df_["sales"], pred)})
    b = bl[bl["split"] == split_name]
    rows += [{"model": c, "split": split_name, "rmsle": rmsle(b["sales"], b[c])} for c in BASELINES]
comparison = (pd.DataFrame(rows).pivot(index="model", columns="split", values="rmsle")[["val", "test"]]
              .sort_values("test").reset_index())
best_baseline_test = comparison[comparison["model"] != "lgbm_global"]["test"].min()
display(comparison)

te_out = te[KEYS + ["date", "sales"]].assign(pred=te_pred)
fam = (te_out.dropna(subset=["sales"]).groupby("family")
       .apply(lambda d: pd.Series({"rmsle": rmsle(d["sales"], d["pred"]),
                                   "actual_total": d["sales"].sum(), "pred_total": d["pred"].sum()}))
       .sort_values("rmsle", ascending=False).reset_index())
display(fam)

imp = (pd.DataFrame({"feature": FEATURES, "gain": final.feature_importance("gain")})
       .sort_values("gain", ascending=False).reset_index(drop=True))
imp["gain_share"] = imp["gain"] / imp["gain"].sum()
display(imp.head(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. MLflow: track, register, promote

# COMMAND ----------

import mlflow
import mlflow.lightgbm
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()

with mlflow.start_run(run_name="lgbm_global") as run:
    mlflow.set_tags({"project": "csci-e103-group-2", "track": "data-science", "model_family": "lightgbm-global"})
    mlflow.log_params({**PARAMS, "best_iteration": best_iter, "model_start": str(MODEL_START.date()),
                       "train_end": str(TRAIN_END.date()), "val_window": f"{VAL_START.date()}..{VAL_END.date()}",
                       "test_window": f"{TEST_START.date()}..{TEST_END.date()}", "horizon": HORIZON,
                       "n_features": len(FEATURES), "n_train_rows": len(tr)})
    mlflow.log_metrics({"val_rmsle": val_rmsle, "test_rmsle": test_rmsle,
                        "best_baseline_test_rmsle": best_baseline_test,
                        "test_improvement_vs_baseline_pct": 100 * (1 - test_rmsle / best_baseline_test)})
    mlflow.log_table(comparison, "eval/model_vs_baselines.json")
    mlflow.log_table(fam, "eval/per_family_test_errors.json")
    mlflow.log_table(imp, "eval/feature_importance.json")
    mlflow.log_dict({"features": FEATURES, "categorical": CATEGORICAL, "vocab": vocab}, "feature_spec.json")

    X_example = te[FEATURES].head(20)
    info = mlflow.lightgbm.log_model(
        final, artifact_path="model",
        signature=infer_signature(X_example, final.predict(X_example)),
        input_example=X_example.head(5),
        registered_model_name=MODEL_NAME)
    run_id = run.info.run_id

new_version = str(info.registered_model_version)
client.set_model_version_tag(MODEL_NAME, new_version, "test_rmsle", f"{test_rmsle:.4f}")
client.set_model_version_tag(MODEL_NAME, new_version, "beats_baseline", str(test_rmsle < best_baseline_test))

# Champion / challenger promotion
try:
    champ = client.get_model_version_by_alias(MODEL_NAME, "champion")
    champ_rmsle = client.get_run(champ.run_id).data.metrics.get("test_rmsle", np.inf)
except Exception:
    champ, champ_rmsle = None, np.inf

if test_rmsle < champ_rmsle:
    client.set_registered_model_alias(MODEL_NAME, "champion", new_version)
    decision = f"version {new_version} promoted to @champion (test RMSLE {test_rmsle:.4f} vs {champ_rmsle:.4f})"
else:
    client.set_registered_model_alias(MODEL_NAME, "challenger", new_version)
    decision = (f"version {new_version} set as @challenger; champion v{champ.version} kept "
                f"({champ_rmsle:.4f} ≤ {test_rmsle:.4f})")
client.update_registered_model(MODEL_NAME, description=(
    "Global LightGBM daily sales forecaster (store x family), 16-day horizon, trained on log1p(sales). "
    "Metric: RMSLE. Scored daily by notebook 03 via the @champion alias."))
print(decision)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Write validation/test forecasts (for the evaluation slides and dashboard)

# COMMAND ----------

forecasts = pd.concat([va_all[KEYS + ["date", "sales"]].assign(pred=va_pred, split="val"),
                       te_out.assign(split="test")], ignore_index=True)
forecasts["model_version"] = new_version
(spark.createDataFrame(forecasts)
    .write.mode("overwrite").option("overwriteSchema", True)
    .saveAsTable(f"{CATALOG}.{SCHEMA}.forecasts_lgbm_eval"))
print(f"Wrote {len(forecasts):,} rows to {CATALOG}.{SCHEMA}.forecasts_lgbm_eval")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. How we would improve the model (for the deck)
# MAGIC - **Shorter-lag models per horizon:** train separate models for days 1–7 that use lag-1 to lag-7 sales; the 16-day minimum lag is the main accuracy cost.
# MAGIC - **Hierarchical reconciliation:** keep store totals and family totals consistent.
# MAGIC - **Tuning:** Optuna or Databricks AutoML over learning rate, leaves and feature sets, tracked in MLflow.
# MAGIC - **More signals:** promotion depth, local events and store openings.
# MAGIC - **Monitoring:** alert when daily RMSLE from `gold_forecast_accuracy` drifts above the baseline, then retrain and re-run champion/challenger.
