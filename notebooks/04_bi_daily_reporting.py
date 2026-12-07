# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 04 - BI Analyst: Daily Reporting Refresh
# MAGIC **CSCI E-103 Final Project, Group 2 — BI Analyst track**
# MAGIC
# MAGIC This is the notebook the daily Databricks Job runs. It only rebuilds the reporting tables behind the dashboard. It changes no permissions so the one-time security setup lives in `05_bi_security_setup`.
# MAGIC
# MAGIC | Coverage | Objective |
# MAGIC |---|---|
# MAGIC | Helps with quering to populate dashboard | (`gold_bi_*` tables) and visualization for dashboard |
# MAGIC | Daily refresh | Job task |
# MAGIC | Visualizations of the insights | `04a` (inline charts), and the dashboard built in the UI |
# MAGIC | Governance with two groups selective access with GRANTs | `05_bi_security_setup` |
# MAGIC
# MAGIC Overall this is created heavy joins (forecast, actuals, stores) runs daily once a day in this notebook and land in small aggregate delta tables. The dashboard then only reads those tables, so it opens fast and the SQL warehouse can auto stop between refreshes.

# COMMAND ----------

dbutils.widgets.text("catalog", "final_sales_project_group_2", "Catalog")
dbutils.widgets.text("science_schema", "dev_felicia", "Schema with Science gold + EDA tables (read)")
dbutils.widgets.text("bi_schema", "dev_felicia", "Schema for BI output tables (write)")
dbutils.widgets.text("source_table", "sales_daily_grid", "Source table (date, store_nbr, family, sales, onpromotion)")

CATALOG = dbutils.widgets.get("catalog")
SCI = dbutils.widgets.get("science_schema")
BI = dbutils.widgets.get("bi_schema")
SOURCE = dbutils.widgets.get("source_table")

TS = lambda name: name if "." in name else f"{CATALOG}.{SCI}.{name}"   # Science / EDA tables (read)
TB = lambda name: f"{CATALOG}.{BI}.{name}"                              # BI tables (write)

def run(sql):
    return spark.sql(sql)

run(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{BI}")
print(f"Reading from {CATALOG}.{SCI} (source: {TS(SOURCE)}) | writing to {CATALOG}.{BI}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pre-check
# MAGIC
# MAGIC The following lists a fast failure with the missing table named, if an upstream task has not been produced to its output. So that in the job this stops the run before a half-updated dashboard is published to downstream users.

# COMMAND ----------

REQUIRED = [SOURCE, "raw_stores", "gold_forecasts", "gold_forecast_accuracy",
            "gold_calendar_patterns", "gold_family_profile", "gold_promo_performance_index",
            "gold_holiday_effects", "gold_monthly_sales_oil", "gold_eda_findings"]
missing = [TS(t) for t in REQUIRED if not spark.catalog.tableExists(TS(t))]
assert not missing, f"Upstream tables missing (run 01, 01a, 03 first): {missing}"

latest_fc = run(f"SELECT MAX(forecast_date) AS d FROM {TS('gold_forecasts')}").first()["d"]
latest_actual = run(f"SELECT MAX(CAST(date AS DATE)) AS d FROM {TS(SOURCE)} WHERE sales IS NOT NULL").first()["d"]
print(f"Pre-flight OK | latest forecast_date: {latest_fc} | latest actual sales date: {latest_actual}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Building the BI layer
# MAGIC
# MAGIC This utimately helps with the forecast which counts for a day using notebook `03` which then issues a new forecast daily. So one target date can have up to 16 forecasts. For the headline forecast-vs-actual views we keep **the most recent forecast issued for each store × family × date** (the shortest horizon, the one the business would actually have acted on). Accuracy by horizon is read separately from `gold_forecast_accuracy`, so nothing is lost.
# MAGIC
# MAGIC `v_bi_scored` is row-level (store × family × day), so it is **analyst-only**. Everything executives see is aggregated from it.

# COMMAND ----------

run(f"""
CREATE OR REPLACE VIEW {TB('v_bi_scored')} AS
WITH latest AS (
  SELECT f.*,
         ROW_NUMBER() OVER (PARTITION BY target_date, store_nbr, family
                            ORDER BY forecast_date DESC, CAST(model_version AS INT) DESC) AS rn
  FROM {TS('gold_forecasts')} f
)
SELECT l.forecast_date, l.target_date, l.horizon_day, l.store_nbr, l.family, l.model_version,
       l.predicted_sales, a.sales AS actual_sales,
       s.city, s.state, s.type AS store_type
FROM latest l
LEFT JOIN {TS(SOURCE)} a
  ON a.date = l.target_date AND a.store_nbr = l.store_nbr AND a.family = l.family
LEFT JOIN {TS('raw_stores')} s ON s.store_nbr = l.store_nbr
WHERE l.rn = 1
""")

# COMMAND ----------

# Daily forecast vs. actual with forecasted days that keep the forecast with a NULL actual
run(f"""
CREATE OR REPLACE TABLE {TB('gold_bi_forecast_vs_actual_daily')} AS
SELECT target_date,
       SUM(predicted_sales)                                              AS predicted_total,
       CASE WHEN COUNT(actual_sales) = 0 THEN NULL ELSE SUM(actual_sales) END AS actual_total,
       SUM(ABS(predicted_sales - actual_sales)) / NULLIF(SUM(actual_sales), 0) AS wape,
       (SUM(CASE WHEN actual_sales IS NOT NULL THEN predicted_sales END) - SUM(actual_sales))
         / NULLIF(SUM(actual_sales), 0) * 100                            AS bias_pct,
       MIN(horizon_day) AS min_horizon_day, MAX(horizon_day) AS max_horizon_day,
       current_timestamp() AS refreshed_at
FROM {TB('v_bi_scored')}
GROUP BY target_date
""")

# Accuracy by forecast horizon (1 to 16 as alluded to earlier). Weighted so the pooled value is exact.
run(f"""
CREATE OR REPLACE TABLE {TB('gold_bi_accuracy_by_horizon')} AS
SELECT horizon_day,
       SUM(rows)                                                   AS scored_rows,
       SQRT(SUM(rmsle * rmsle * rows) / NULLIF(SUM(rows), 0))      AS rmsle,
       SUM(wape * total_actual)
         / NULLIF(SUM(CASE WHEN wape IS NOT NULL THEN total_actual END), 0) AS wape,
       SUM(total_predicted) / NULLIF(SUM(total_actual), 0) - 1     AS bias_ratio
FROM {TS('gold_forecast_accuracy')}
GROUP BY horizon_day
""")

# Accuracy over time (one point per forecast date).
run(f"""
CREATE OR REPLACE TABLE {TB('gold_bi_accuracy_trend')} AS
SELECT forecast_date, model_version,
       SUM(rows)                                                   AS scored_rows,
       SQRT(SUM(rmsle * rmsle * rows) / NULLIF(SUM(rows), 0))      AS rmsle,
       SUM(wape * total_actual)
         / NULLIF(SUM(CASE WHEN wape IS NOT NULL THEN total_actual END), 0) AS wape,
       SUM(total_predicted) / NULLIF(SUM(total_actual), 0) - 1     AS bias_ratio
FROM {TS('gold_forecast_accuracy')}
GROUP BY forecast_date, model_version
""")

# Families are forecast well or badly (executive-safe: no store detail).
run(f"""
CREATE OR REPLACE TABLE {TB('gold_bi_family_accuracy')} AS
SELECT family,
       SUM(actual_sales)    AS total_actual,
       SUM(predicted_sales) AS total_predicted,
       SUM(ABS(predicted_sales - actual_sales)) / NULLIF(SUM(actual_sales), 0) AS wape,
       (SUM(predicted_sales) - SUM(actual_sales)) / NULLIF(SUM(actual_sales), 0) * 100 AS bias_pct,
       SQRT(AVG(POW(LN(1 + predicted_sales) - LN(1 + actual_sales), 2))) AS rmsle
FROM {TB('v_bi_scored')}
WHERE actual_sales IS NOT NULL
GROUP BY family
""")

# Store level accuracy: ANALYST ONLY (store detail).
run(f"""
CREATE OR REPLACE TABLE {TB('gold_bi_store_accuracy')} AS
SELECT store_nbr, city, state, store_type,
       SUM(actual_sales)    AS total_actual,
       SUM(predicted_sales) AS total_predicted,
       SUM(ABS(predicted_sales - actual_sales)) / NULLIF(SUM(actual_sales), 0) AS wape,
       (SUM(predicted_sales) - SUM(actual_sales)) / NULLIF(SUM(actual_sales), 0) * 100 AS bias_pct
FROM {TB('v_bi_scored')}
WHERE actual_sales IS NOT NULL
GROUP BY store_nbr, city, state, store_type
""")

# COMMAND ----------

# Sales trends with daily totals. The 7-day moving average and year-over-year.
run(f"""
CREATE OR REPLACE TABLE {TB('gold_bi_sales_trend')} AS
WITH d AS (
  SELECT CAST(date AS DATE) AS date, SUM(sales) AS total_sales
  FROM {TS(SOURCE)} WHERE sales IS NOT NULL GROUP BY CAST(date AS DATE)
)
SELECT d.date, d.total_sales,
       AVG(d.total_sales) OVER (ORDER BY d.date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS ma7_sales,
       d.total_sales / NULLIF(p.total_sales, 0) - 1 AS yoy_pct
FROM d LEFT JOIN d p ON p.date = date_sub(d.date, 364)
""")

# Last 90 days with actuals, by state and store type.
run(f"""
CREATE OR REPLACE TABLE {TB('gold_bi_sales_by_state')} AS
WITH recent AS (
  SELECT a.sales, s.state, s.type AS store_type
  FROM {TS(SOURCE)} a JOIN {TS('raw_stores')} s ON s.store_nbr = a.store_nbr
  WHERE a.sales IS NOT NULL
    AND CAST(a.date AS DATE) > date_sub((SELECT MAX(CAST(date AS DATE)) FROM {TS(SOURCE)} WHERE sales IS NOT NULL), 90)
)
SELECT state, store_type, SUM(sales) AS total_sales,
       SUM(sales) / SUM(SUM(sales)) OVER () AS share_of_sales
FROM recent GROUP BY state, store_type
""")

# Single row KPI strip for the dashboard header.
run(f"""
CREATE OR REPLACE TABLE {TB('gold_bi_kpis')} AS
SELECT (SELECT MAX(forecast_date) FROM {TS('gold_forecasts')})                  AS latest_forecast_date,
       (SELECT MAX(CAST(model_version AS INT)) FROM {TS('gold_forecasts')})     AS latest_model_version,
       COUNT(*)                                                                  AS scored_rows,
       SUM(ABS(predicted_sales - actual_sales)) / NULLIF(SUM(actual_sales), 0)   AS wape,
       (SUM(predicted_sales) - SUM(actual_sales)) / NULLIF(SUM(actual_sales), 0) * 100 AS bias_pct,
       SQRT(AVG(POW(LN(1 + predicted_sales) - LN(1 + actual_sales), 2)))         AS rmsle,
       SUM(actual_sales)                                                         AS total_actual,
       current_timestamp()                                                       AS refreshed_at
FROM {TB('v_bi_scored')}
WHERE actual_sales IS NOT NULL
""")
display(spark.table(TB("gold_bi_kpis")))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Dashboard Datasets and Visualization
# MAGIC The dashboard that is created using the SQL via the dataset per queries
# MAGIC
# MAGIC | Visual | Dataset |
# MAGIC |---|---|
# MAGIC | KPI strip | `kpis`|
# MAGIC | Forecast vs. Actual | `forecast_vs_actual` |
# MAGIC | Accuarcy by Horizon | `accuaracy_by_horizon` |
# MAGIC | Accuracy over time | `accuracy_trend` |
# MAGIC | Family accuracy | `family_accuracy` |
# MAGIC | Sales Trend | `sales_trend` |
# MAGIC | Weekday and payday | `calendar_patterns` |
# MAGIC | Promotion Association | `promo_index` |
# MAGIC | Holiday effects | `holiday_effects` |
# MAGIC | Sales vs. Oil Price | `sales_oil` |
# MAGIC | Sales by state | `sales_by_state` |
# MAGIC | Store Accuracy (analyst dashboard) | `store_accuracy` |

# COMMAND ----------

# The following datasets are used by the dashboard
DATASETS = {
 "kpis": f"SELECT * FROM {TB('gold_bi_kpis')}",
 "forecast_vs_actual": f"SELECT target_date, predicted_total, actual_total, wape, bias_pct FROM {TB('gold_bi_forecast_vs_actual_daily')} ORDER BY target_date",
 "accuracy_by_horizon": f"SELECT horizon_day, rmsle, wape, bias_ratio, scored_rows FROM {TB('gold_bi_accuracy_by_horizon')} ORDER BY horizon_day",
 "accuracy_trend": f"SELECT forecast_date, model_version, rmsle, wape, bias_ratio FROM {TB('gold_bi_accuracy_trend')} ORDER BY forecast_date",
 "family_accuracy": f"SELECT family, wape, bias_pct, rmsle, total_actual FROM {TB('gold_bi_family_accuracy')} ORDER BY total_actual DESC",
 "sales_trend": f"SELECT date, total_sales, ma7_sales, yoy_pct FROM {TB('gold_bi_sales_trend')} ORDER BY date",
 "calendar_patterns": f"SELECT pattern, index_or_lift FROM {TS('gold_calendar_patterns')}",
 "promo_index": f"SELECT family, median_lift, matched_groups, evidence FROM {TS('gold_promo_performance_index')} ORDER BY median_lift DESC",
 "holiday_effects": f"SELECT date, holiday_type, description, vs_same_weekday FROM {TS('gold_holiday_effects')} ORDER BY date",
 "sales_oil": f"SELECT date, sales, oil_price FROM {TS('gold_monthly_sales_oil')} ORDER BY date",
 "sales_by_state": f"SELECT state, SUM(total_sales) AS total_sales, SUM(share_of_sales) AS share FROM {TB('gold_bi_sales_by_state')} GROUP BY state ORDER BY total_sales DESC",
 "store_accuracy": f"SELECT store_nbr, city, state, store_type, wape, bias_pct, total_actual FROM {TB('gold_bi_store_accuracy')} ORDER BY wape DESC",
}

for name, q in DATASETS.items():
    n = spark.sql(q).count()
    print(f"-- dataset: {name} ({n:,} rows)\n{q};\n")

# COMMAND ----------

# Preview of the data
display(spark.sql(DATASETS["forecast_vs_actual"]))
display(spark.sql(DATASETS["accuracy_by_horizon"]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Daily refresh which is a job setup
# MAGIC The overall dashboard is only as fresh as the tables it reads, so the refresh is a dependent on the Databricks Job:
# MAGIC
# MAGIC The following is dependent on the ingestion from the Data Engineer and `03` from Data Scientist taht are filled to this notebook for the rebuilt of the `gold_bi_*`

# COMMAND ----------

# Read only check
display(run(f"SHOW GRANTS ON TABLE {TB('gold_bi_kpis')}"))