# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 00 — Shared Feature Library
# MAGIC Feature code used by exploratory analysis (`01a_eda_and_insights`), training (`02_features_and_lightgbm`), and daily scoring (`03_batch_scoring`), so the model always sees features built the exact same way.
# MAGIC Run it from another notebook with `%run ./00_feature_lib`; it defines functions and constants only and reads no data.
# MAGIC
# MAGIC **Leakage rule:** sales-, transactions- and oil-based features use data at least `HORIZON` (16) days old, and strictly mask values after `cutoff` when `cutoff` is supplied. Promotions, store attributes, holidays and calendar fields are known in advance.

# COMMAND ----------

import numpy as np
import pandas as pd

KEYS = ["store_nbr", "family"]
HORIZON = 16
TRAIN_END = pd.Timestamp("2017-07-14")
VAL_START, VAL_END = pd.Timestamp("2017-07-15"), pd.Timestamp("2017-07-30")
TEST_START, TEST_END = pd.Timestamp("2017-07-31"), pd.Timestamp("2017-08-15")
EARTHQUAKE = (pd.Timestamp("2016-04-16"), pd.Timestamp("2016-05-15"))

LAGS = [16, 17, 18, 19, 20, 21, 28, 35, 42, 364]
ROLL_WINDOWS = [7, 14, 28, 56, 112]
CATEGORICAL = ["store_code", "family_code", "city_code", "state_code", "store_type_code", "cluster"]
FEATURES = (
    CATEGORICAL
    + [f"lag_{l}" for l in LAGS]
    + [f"roll_mean_{w}" for w in ROLL_WINDOWS]
    + [
        "roll_std_28", "dow_mean_4w", "zero_share_56",
        "onpromotion", "promo_log", "promo_ma28", "promo_vs_ma28",
        "dow", "dom", "month", "doy", "year", "is_payday", "days_since_payday", "earthquake",
        "hol_national", "event_national", "hol_regional", "hol_local", "hol_any", "is_workday",
        "oil_lag16", "oil_ma28_lag16", "txn_lag16", "txn_ma28_lag16",
    ]
)


def rmsle(y_true, y_pred):
    """Root Mean Squared Logarithmic Error (official Kaggle metric)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    mask = ~np.isnan(y_true)
    return float(np.sqrt(np.mean((np.log1p(y_pred[mask]) - np.log1p(y_true[mask])) ** 2)))


def forecast_metrics(y_true, y_pred):
    """RMSLE (primary), MAE, RMSE, WAPE and bias % over rows with known actuals.
    WAPE = sum|error| / sum(actual); bias % = (sum(pred) - sum(actual)) / sum(actual). Null when actuals sum to 0."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    m = ~np.isnan(y_true)
    y, p = y_true[m], y_pred[m]
    if len(y) == 0:
        return {"rows": 0, "rmsle": None, "mae": None, "rmse": None, "wape": None, "bias_pct": None}
    err = p - y
    tot = y.sum()
    return {
        "rows": int(len(y)),
        "rmsle": float(np.sqrt(np.mean((np.log1p(p) - np.log1p(y)) ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "wape": float(np.abs(err).sum() / tot) if tot > 0 else None,
        "bias_pct": float(100 * err.sum() / tot) if tot > 0 else None,
    }


def to_date(df):
    """Standardize date column to pandas datetime64[ns]."""
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def make_vocab(stores, families):
    """Fixed category -> integer codes (JSON-safe str keys), so training and scoring encode identically."""
    return {
        "family": {str(v): i for i, v in enumerate(sorted(set(families)))},
        "city": {str(v): i for i, v in enumerate(sorted(stores["city"].unique()))},
        "state": {str(v): i for i, v in enumerate(sorted(stores["state"].unique()))},
        "store_type": {str(v): i for i, v in enumerate(sorted(stores["type"].unique()))},
    }

# COMMAND ----------

def holiday_features(holidays, stores, dates):
    """Per (date, store_nbr) holiday flags matched to each store's city/state.
    Transferred holidays are dropped (not observed that day); 'Work Day' is a make-up working day."""
    h = holidays[holidays["transferred"].astype(str).str.lower() != "true"].copy()
    workday = h[h["type"] == "Work Day"]
    h = h[h["type"] != "Work Day"]
    h["is_event"] = (h["type"] == "Event").astype(int)
    h["is_hol"] = (h["type"] != "Event").astype(int)

    frame = (
        stores[["store_nbr", "city", "state"]]
        .assign(_k=1)
        .merge(pd.DataFrame({"date": dates, "_k": 1}), on="_k")
        .drop(columns="_k")
    )
    nat = h[h["locale"] == "National"].groupby("date")[["is_hol", "is_event"]].max()
    nat.columns = ["hol_national", "event_national"]
    reg = h[h["locale"] == "Regional"].groupby(["date", "locale_name"])["is_hol"].max().rename("hol_regional")
    loc = h[h["locale"] == "Local"].groupby(["date", "locale_name"])["is_hol"].max().rename("hol_local")

    frame = frame.merge(nat.reset_index(), on="date", how="left")
    frame = frame.merge(reg.reset_index().rename(columns={"locale_name": "state"}), on=["date", "state"], how="left")
    frame = frame.merge(loc.reset_index().rename(columns={"locale_name": "city"}), on=["date", "city"], how="left")
    frame["is_workday"] = frame["date"].isin(workday["date"]).astype(int)
    cols = ["hol_national", "event_national", "hol_regional", "hol_local"]
    frame[cols] = frame[cols].fillna(0).astype(int)
    frame["hol_any"] = frame[["hol_national", "hol_regional", "hol_local"]].max(axis=1)
    return frame.drop(columns=["city", "state"])


def oil_features(oil, dates, cutoff=None):
    """Forward-fill only (weekends/holidays carry the last published price); masks oil strictly after cutoff
    before reindexing so future oil prices can never leak into historical or horizon windows."""
    oil_valid = oil.drop_duplicates("date").copy()
    if cutoff is not None:
        oil_valid = oil_valid[oil_valid["date"] <= cutoff]

    o = (
        oil_valid.set_index("date")["dcoilwtico"]
        .sort_index()
        .reindex(dates)
        .ffill()
        .rename("oil")
        .to_frame()
    )
    o["oil_lag16"] = o["oil"].shift(HORIZON)
    o["oil_ma28_lag16"] = o["oil"].rolling(28, min_periods=1).mean().shift(HORIZON)
    return o.drop(columns="oil").rename_axis("date").reset_index()


def transaction_features(transactions, stores, dates, cutoff=None):
    """Masks transactions strictly after cutoff before computing lagged features."""
    txn_valid = transactions.copy()
    if cutoff is not None:
        txn_valid = txn_valid[txn_valid["date"] <= cutoff]

    t = (
        stores[["store_nbr"]]
        .assign(_k=1)
        .merge(pd.DataFrame({"date": dates, "_k": 1}), on="_k")
        .drop(columns="_k")
        .merge(txn_valid, on=["store_nbr", "date"], how="left")
        .sort_values(["store_nbr", "date"])
    )
    t["lt"] = np.log1p(t["transactions"])
    t["txn_lag16"] = t.groupby("store_nbr")["lt"].shift(HORIZON)
    t["txn_ma28_lag16"] = t.groupby("store_nbr")["txn_lag16"].transform(
        lambda x: x.rolling(28, min_periods=1).mean()
    )
    return t[["store_nbr", "date", "txn_lag16", "txn_ma28_lag16"]]


def sales_features(df):
    """df: complete daily grid. Uses only sales >= HORIZON (16) days old."""
    df = df.sort_values(KEYS + ["date"]).copy()
    df["ls"] = np.log1p(df["sales"])
    g = df.groupby(KEYS, sort=False)["ls"]
    for l in LAGS:
        df[f"lag_{l}"] = g.shift(l)
    base = df.groupby(KEYS, sort=False)["lag_16"]
    for w in ROLL_WINDOWS:
        df[f"roll_mean_{w}"] = base.transform(lambda x: x.rolling(w, min_periods=1).mean())
    df["roll_std_28"] = base.transform(lambda x: x.rolling(28, min_periods=2).std())
    df["dow_mean_4w"] = df[["lag_21", "lag_28", "lag_35", "lag_42"]].mean(axis=1)
    df["z"] = (df["lag_16"] == 0).astype(float).where(df["lag_16"].notna())
    df["zero_share_56"] = df.groupby(KEYS, sort=False)["z"].transform(
        lambda x: x.rolling(56, min_periods=1).mean()
    )
    df["promo_log"] = np.log1p(df["onpromotion"])
    df["promo_ma28"] = df.groupby(KEYS, sort=False)["onpromotion"].transform(
        lambda x: x.rolling(28, min_periods=1).mean()
    )
    df["promo_vs_ma28"] = df["onpromotion"] - df["promo_ma28"]
    return df.drop(columns=["ls", "z"])


def calendar_features(df):
    d = df["date"]
    df["dow"] = d.dt.dayofweek.astype("int64")
    df["dom"] = d.dt.day.astype("int64")
    df["month"] = d.dt.month.astype("int64")
    df["doy"] = d.dt.dayofyear.astype("int64")
    df["year"] = d.dt.year.astype("int64")
    df["is_payday"] = ((d.dt.day == 15) | d.dt.is_month_end).astype("int64")
    df["days_since_payday"] = np.where(d.dt.day >= 15, d.dt.day - 15, d.dt.day).astype("int64")
    df["earthquake"] = ((d >= EARTHQUAKE[0]) & (d <= EARTHQUAKE[1])).astype("int64")
    return df


def build_features(grid, stores, oil, holidays, transactions, vocab, cutoff=None):
    """grid: one row per store x family x day (sales NaN where unknown/closed).
    When `cutoff` is provided, sales, oil, and transactions strictly after `cutoff` are masked."""
    work_grid = grid.copy()
    if cutoff is not None:
        work_grid.loc[work_grid["date"] > cutoff, "sales"] = np.nan

    dates = pd.date_range(work_grid["date"].min(), work_grid["date"].max(), freq="D")
    df = calendar_features(sales_features(work_grid))
    df = df.merge(stores[["store_nbr", "city", "state", "type", "cluster"]], on="store_nbr", how="left")
    df = df.merge(holiday_features(holidays, stores, dates), on=["date", "store_nbr"], how="left")
    df = df.merge(oil_features(oil, dates, cutoff=cutoff), on="date", how="left")
    df = df.merge(transaction_features(transactions, stores, dates, cutoff=cutoff), on=["store_nbr", "date"], how="left")

    df["store_code"] = df["store_nbr"].astype("int64")
    df["cluster"] = df["cluster"].astype("int64")
    df["family_code"] = df["family"].astype(str).map(vocab["family"]).fillna(-1).astype("int64")
    df["city_code"] = df["city"].astype(str).map(vocab["city"]).fillna(-1).astype("int64")
    df["state_code"] = df["state"].astype(str).map(vocab["state"]).fillna(-1).astype("int64")
    df["store_type_code"] = df["type"].astype(str).map(vocab["store_type"]).fillna(-1).astype("int64")

    hol = ["hol_national", "event_national", "hol_regional", "hol_local", "hol_any", "is_workday"]
    df[hol] = df[hol].fillna(0).astype("int64")
    df["onpromotion"] = df["onpromotion"].fillna(0).astype(float)
    return df.drop(columns=["city", "state", "type"]).sort_values(KEYS + ["date"]).reset_index(drop=True)


def dead_series(grid, cutoff, days=56, min_observed=28):
    """Series that are inactive at the cutoff: at least `min_observed` recorded days in the
    `days` before cutoff, and every one of them zero. Series with missing history are NOT
    treated as inactive (unknown is not zero)."""
    recent = grid[(grid["date"] > cutoff - pd.Timedelta(days=days)) & (grid["date"] <= cutoff)]
    g = recent.groupby(KEYS)["sales"].agg(observed="count", total=lambda s: s.sum(min_count=1))
    dead = g[(g["observed"] >= min_observed) & (g["total"] == 0)]
    return dead.reset_index()[KEYS]


def apply_dead_rule(df, preds, grid, cutoff):
    """Force predictions to 0.0 for series confirmed inactive over the prior 56 days."""
    flag = df[KEYS].merge(dead_series(grid, cutoff).assign(_dead=1), on=KEYS, how="left")["_dead"]
    return np.where(flag.fillna(0).to_numpy() == 1, 0.0, preds)