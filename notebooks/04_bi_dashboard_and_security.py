# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 04 — BI Analyst: Dashboard Datasets, Daily Refresh, and Security Model
# MAGIC **CSCI E-103 Final Project, Group 2 — BI Analyst track**
# MAGIC
# MAGIC Turns the Gold tables from the Data Engineers, the EDA notebook (`01a`) and the Data Scientists (`03` to the `gold_forecasts`, `gold_forecast_accuracy`) into dashboard ready tables which is then secured them with Unity Catalog grants (solely for governance purposes).
# MAGIC
# MAGIC | Coverage | Objective |
# MAGIC |---|---|
# MAGIC | 1. Helps with quering to populate Databricks dashboard | (`gold_bi_*` tables) and visualization for dashboard |
# MAGIC | 2. Daily refresh | daily dashboard task |
# MAGIC | 3. Visualizations of the insights | Visualization with data |
# MAGIC | 4. Governance with two groups selective access with GRANTs | Helps with governance and accessibility |
# MAGIC
# MAGIC Overall this is created heavy joins (forecast, actuals, stores) runs daily once a day in this notebook and land in small aggregate delta tables. The dashboard then only reads those tables, so it opens fast and the SQL warehouse can auto stop between refreshes.
# MAGIC
# MAGIC Ultimately it runs through the sequential notebook order 04 but the following needs `gold_forecasts` and `gold_forecast_accuracy`  that are taken from `03` notebook.

# COMMAND ----------

dbutils.widgets.text("catalog", "final_sales_project_group_2", "Catalog")
dbutils.widgets.text("schema", "dev_felicia", "Schema")
dbutils.widgets.text("source_table", "sales_daily_grid", "Source table (date, store_nbr, family, sales, onpromotion)")
dbutils.widgets.text("analyst_group", "group2_bi_analysts", "UC group: full access")
dbutils.widgets.text("exec_group", "group2_executives", "UC group: aggregates only")
dbutils.widgets.dropdown("fallback_mode", "demo", ["demo", "skip"], "If a group does not exist")
dbutils.widgets.text("analyst_fallback", "", "Demo analyst principal (blank = current user)")
dbutils.widgets.text("exec_fallback", "account users", "Demo executive principal (user email or 'account users')")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
SOURCE = dbutils.widgets.get("source_table")
ANALYSTS = dbutils.widgets.get("analyst_group")
EXECS = dbutils.widgets.get("exec_group")
FALLBACK_MODE = dbutils.widgets.get("fallback_mode")
CURRENT_USER = spark.sql("SELECT current_user()").first()[0]
ANALYST_FALLBACK = dbutils.widgets.get("analyst_fallback").strip() or CURRENT_USER
EXEC_FALLBACK = dbutils.widgets.get("exec_fallback").strip()
T = lambda name: name if "." in name else f"{CATALOG}.{SCHEMA}.{name}"  # same convention as notebook 03

def run(sql):
    return spark.sql(sql)

print(f"Working in {CATALOG}.{SCHEMA} | source: {T(SOURCE)} | user: {CURRENT_USER}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Building the BI layer
# MAGIC
# MAGIC This utimately helps with the forecast which counts for a day using notebook `03` which then issues a new forecast daily. So one target date can have up to 16 forecasts. For the headline forecast-vs-actual views we keep **the most recent forecast issued for each store × family × date** (the shortest horizon, the one the business would actually have acted on). Accuracy by horizon is read separately from `gold_forecast_accuracy`, so nothing is lost.
# MAGIC
# MAGIC `v_bi_scored` is row-level (store × family × day), so it is **analyst-only**. Everything executives see is aggregated from it.

# COMMAND ----------

run(f"""
CREATE OR REPLACE VIEW {T('v_bi_scored')} AS
WITH latest AS (
  SELECT f.*,
         ROW_NUMBER() OVER (PARTITION BY target_date, store_nbr, family
                            ORDER BY forecast_date DESC, CAST(model_version AS INT) DESC) AS rn
  FROM {T('gold_forecasts')} f
)
SELECT l.forecast_date, l.target_date, l.horizon_day, l.store_nbr, l.family, l.model_version,
       l.predicted_sales, a.sales AS actual_sales,
       s.city, s.state, s.type AS store_type
FROM latest l
LEFT JOIN {T(SOURCE)} a
  ON a.date = l.target_date AND a.store_nbr = l.store_nbr AND a.family = l.family
LEFT JOIN {T('raw_stores')} s ON s.store_nbr = l.store_nbr
WHERE l.rn = 1
""")

# COMMAND ----------

# Daily forecast vs. actual with forecasted days that keep the forecast with a NULL actual
run(f"""
CREATE OR REPLACE TABLE {T('gold_bi_forecast_vs_actual_daily')} AS
SELECT target_date,
       SUM(predicted_sales)                                              AS predicted_total,
       CASE WHEN COUNT(actual_sales) = 0 THEN NULL ELSE SUM(actual_sales) END AS actual_total,
       SUM(ABS(predicted_sales - actual_sales)) / NULLIF(SUM(actual_sales), 0) AS wape,
       (SUM(CASE WHEN actual_sales IS NOT NULL THEN predicted_sales END) - SUM(actual_sales))
         / NULLIF(SUM(actual_sales), 0) * 100                            AS bias_pct,
       MIN(horizon_day) AS min_horizon_day, MAX(horizon_day) AS max_horizon_day,
       current_timestamp() AS refreshed_at
FROM {T('v_bi_scored')}
GROUP BY target_date
""")

# Accuracy by forecast horizon (1 to 16 as alluded to earlier). Weighted so the pooled value is exact.
run(f"""
CREATE OR REPLACE TABLE {T('gold_bi_accuracy_by_horizon')} AS
SELECT horizon_day,
       SUM(rows)                                                   AS scored_rows,
       SQRT(SUM(rmsle * rmsle * rows) / NULLIF(SUM(rows), 0))      AS rmsle,
       SUM(wape * total_actual)
         / NULLIF(SUM(CASE WHEN wape IS NOT NULL THEN total_actual END), 0) AS wape,
       SUM(total_predicted) / NULLIF(SUM(total_actual), 0) - 1     AS bias_ratio
FROM {T('gold_forecast_accuracy')}
GROUP BY horizon_day
""")

# Accuracy over time (one point per forecast date).
run(f"""
CREATE OR REPLACE TABLE {T('gold_bi_accuracy_trend')} AS
SELECT forecast_date, model_version,
       SUM(rows)                                                   AS scored_rows,
       SQRT(SUM(rmsle * rmsle * rows) / NULLIF(SUM(rows), 0))      AS rmsle,
       SUM(wape * total_actual)
         / NULLIF(SUM(CASE WHEN wape IS NOT NULL THEN total_actual END), 0) AS wape,
       SUM(total_predicted) / NULLIF(SUM(total_actual), 0) - 1     AS bias_ratio
FROM {T('gold_forecast_accuracy')}
GROUP BY forecast_date, model_version
""")

# Families are forecast well or badly (executive-safe: no store detail).
run(f"""
CREATE OR REPLACE TABLE {T('gold_bi_family_accuracy')} AS
SELECT family,
       SUM(actual_sales)    AS total_actual,
       SUM(predicted_sales) AS total_predicted,
       SUM(ABS(predicted_sales - actual_sales)) / NULLIF(SUM(actual_sales), 0) AS wape,
       (SUM(predicted_sales) - SUM(actual_sales)) / NULLIF(SUM(actual_sales), 0) * 100 AS bias_pct,
       SQRT(AVG(POW(LN(1 + predicted_sales) - LN(1 + actual_sales), 2))) AS rmsle
FROM {T('v_bi_scored')}
WHERE actual_sales IS NOT NULL
GROUP BY family
""")

# Store level accuracy: ANALYST ONLY (store detail).
run(f"""
CREATE OR REPLACE TABLE {T('gold_bi_store_accuracy')} AS
SELECT store_nbr, city, state, store_type,
       SUM(actual_sales)    AS total_actual,
       SUM(predicted_sales) AS total_predicted,
       SUM(ABS(predicted_sales - actual_sales)) / NULLIF(SUM(actual_sales), 0) AS wape,
       (SUM(predicted_sales) - SUM(actual_sales)) / NULLIF(SUM(actual_sales), 0) * 100 AS bias_pct
FROM {T('v_bi_scored')}
WHERE actual_sales IS NOT NULL
GROUP BY store_nbr, city, state, store_type
""")

# COMMAND ----------

# Sales trends with daily totals. The 7-day moving average and year-over-year.
run(f"""
CREATE OR REPLACE TABLE {T('gold_bi_sales_trend')} AS
WITH d AS (
  SELECT CAST(date AS DATE) AS date, SUM(sales) AS total_sales
  FROM {T(SOURCE)} WHERE sales IS NOT NULL GROUP BY CAST(date AS DATE)
)
SELECT d.date, d.total_sales,
       AVG(d.total_sales) OVER (ORDER BY d.date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS ma7_sales,
       d.total_sales / NULLIF(p.total_sales, 0) - 1 AS yoy_pct
FROM d LEFT JOIN d p ON p.date = date_sub(d.date, 364)
""")

# Last 90 days with actuals, by state and store type.
run(f"""
CREATE OR REPLACE TABLE {T('gold_bi_sales_by_state')} AS
WITH recent AS (
  SELECT a.*, s.state, s.type AS store_type
  FROM {T(SOURCE)} a JOIN {T('raw_stores')} s ON s.store_nbr = a.store_nbr
  WHERE a.sales IS NOT NULL
    AND CAST(a.date AS DATE) > date_sub((SELECT MAX(CAST(date AS DATE)) FROM {T(SOURCE)} WHERE sales IS NOT NULL), 90)
)
SELECT state, store_type, SUM(sales) AS total_sales,
       SUM(sales) / SUM(SUM(sales)) OVER () AS share_of_sales
FROM recent GROUP BY state, store_type
""")

# Single row KPI strip for the dashboard header.
run(f"""
CREATE OR REPLACE TABLE {T('gold_bi_kpis')} AS
SELECT (SELECT MAX(forecast_date) FROM {T('gold_forecasts')})                  AS latest_forecast_date,
       (SELECT MAX(CAST(model_version AS INT)) FROM {T('gold_forecasts')})     AS latest_model_version,
       COUNT(*)                                                                 AS scored_rows,
       SUM(ABS(predicted_sales - actual_sales)) / NULLIF(SUM(actual_sales), 0)  AS wape,
       (SUM(predicted_sales) - SUM(actual_sales)) / NULLIF(SUM(actual_sales), 0) * 100 AS bias_pct,
       SQRT(AVG(POW(LN(1 + predicted_sales) - LN(1 + actual_sales), 2)))        AS rmsle,
       SUM(actual_sales)                                                        AS total_actual,
       current_timestamp()                                                      AS refreshed_at
FROM {T('v_bi_scored')}
WHERE actual_sales IS NOT NULL
""")
display(spark.table(T("gold_bi_kpis")))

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
 "kpis": f"SELECT * FROM {T('gold_bi_kpis')}",
 "forecast_vs_actual": f"SELECT target_date, predicted_total, actual_total, wape, bias_pct FROM {T('gold_bi_forecast_vs_actual_daily')} ORDER BY target_date",
 "accuracy_by_horizon": f"SELECT horizon_day, rmsle, wape, bias_ratio, scored_rows FROM {T('gold_bi_accuracy_by_horizon')} ORDER BY horizon_day",
 "accuracy_trend": f"SELECT forecast_date, model_version, rmsle, wape, bias_ratio FROM {T('gold_bi_accuracy_trend')} ORDER BY forecast_date",
 "family_accuracy": f"SELECT family, wape, bias_pct, rmsle, total_actual FROM {T('gold_bi_family_accuracy')} ORDER BY total_actual DESC",
 "sales_trend": f"SELECT date, total_sales, ma7_sales, yoy_pct FROM {T('gold_bi_sales_trend')} ORDER BY date",
 "calendar_patterns": f"SELECT pattern, index_or_lift FROM {T('gold_calendar_patterns')}",
 "promo_index": f"SELECT family, median_lift, matched_groups, evidence FROM {T('gold_promo_performance_index')} ORDER BY median_lift DESC",
 "holiday_effects": f"SELECT date, holiday_type, description, vs_same_weekday FROM {T('gold_holiday_effects')} ORDER BY date",
 "sales_oil": f"SELECT date, sales, oil_price FROM {T('gold_monthly_sales_oil')} ORDER BY date",
 "sales_by_state": f"SELECT state, SUM(total_sales) AS total_sales, SUM(share_of_sales) AS share FROM {T('gold_bi_sales_by_state')} GROUP BY state ORDER BY total_sales DESC",
 "store_accuracy": f"SELECT store_nbr, city, state, store_type, wape, bias_pct, total_actual FROM {T('gold_bi_store_accuracy')} ORDER BY wape DESC",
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
# MAGIC ## 3. Daily refresh
# MAGIC The dashboard created on Databricks freshes as the tables it reads. So the refresh is a Databricks Job. This is ingesting the bronze, silver, and gold that is done from the Data Scientists. Here, it is rebuilt `gold_bi_` tables that re-apply grants and have the dashboard task.
# MAGIC
# MAGIC The following is created by "job" on databricks which uses this notebook as the task and is dependent on the dashboard. 

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Security model that has two groups with selective access with GRANTs
# MAGIC
# MAGIC | Group | Who | Visibility |
# MAGIC |---|---|---|
# MAGIC | `group2_bi_analysts` | analysts, data scientists, data engineers | everything in the schema which also includes store-level and raw data |
# MAGIC | `group2_executives` | business enterprise viewers | aggregates only with nothing raw |
# MAGIC
# MAGIC
# MAGIC Unity Catalog is a group sees nothing until it is granted `USE CATALOG` and `USE SCHEMA` plus `SELECT` on specific objects. Grants on a schema flow down to all current and future tables in it which is right for analysts but wrong for executives.

# COMMAND ----------

def resolve_principal(group, fallback):
    """Probe whether the `group` exists by granting it the one privilege it needs anyway (USE CATALOG).
    Returns (principal, kind) where kind is 'group', 'fallback' or None."""
    try:
        run(f"GRANT USE CATALOG ON CATALOG {CATALOG} TO `{group}`")
        print(f"OK     group `{group}` exists")
        return group, "group"
    except Exception as e:
        msg = str(e)
        if "PRINCIPAL_DOES_NOT_EXIST" in msg or "Could not find principal" in msg:
            if FALLBACK_MODE == "demo" and fallback:
                print(f"NOTE   group `{group}` not found -> demo stand-in `{fallback}`")
                return fallback, "fallback"
            print(f"SKIP   group `{group}` not found and fallback_mode=skip")
        else:
            print(f"FAILED probing `{group}`: {msg.splitlines()[0]}")
        return None, None

ANALYST_P, ANALYST_KIND = resolve_principal(ANALYSTS, ANALYST_FALLBACK)
EXEC_P, EXEC_KIND = resolve_principal(EXECS, EXEC_FALLBACK)

# COMMAND ----------

# Aggregated for business enterprise
EXEC_TABLES = [
    "gold_bi_kpis", "gold_bi_forecast_vs_actual_daily", "gold_bi_accuracy_by_horizon",
    "gold_bi_accuracy_trend", "gold_bi_family_accuracy", "gold_bi_sales_trend", "gold_bi_sales_by_state",
    "gold_calendar_patterns", "gold_family_profile", "gold_promo_performance_index",
    "gold_holiday_effects", "gold_monthly_sales_oil", "gold_eda_findings",
]

results = []
def safe(stmt):
    try:
        run(stmt); results.append(("OK", stmt))
    except Exception as e:
        results.append(("FAILED", f"{stmt} -> {str(e).splitlines()[0]}"))

# Full read access to the schema with tables, views, current, and future
if ANALYST_P: 
    safe(f"GRANT USE CATALOG ON CATALOG {CATALOG} TO `{ANALYST_P}`")
    safe(f"GRANT USE SCHEMA ON SCHEMA {CATALOG}.{SCHEMA} TO `{ANALYST_P}`")
    safe(f"GRANT SELECT ON SCHEMA {CATALOG}.{SCHEMA} TO `{ANALYST_P}`")

# Helps with navigate to the schema
if EXEC_P:
    safe(f"GRANT USE CATALOG ON CATALOG {CATALOG} TO `{EXEC_P}`")
    safe(f"GRANT USE SCHEMA ON SCHEMA {CATALOG}.{SCHEMA} TO `{EXEC_P}`")
    for t in EXEC_TABLES:
        safe(f"GRANT SELECT ON TABLE {T(t)} TO `{EXEC_P}`")

ok = sum(1 for s, _ in results if s == "OK")
print(f"Grants applied: {ok} OK, {len(results) - ok} failed")
for s, m in results:
    if s != "OK":
        print("FAILED", m)
print(f"Analyst role  -> {ANALYST_P} ({ANALYST_KIND})")
print(f"Executive role -> {EXEC_P} ({EXEC_KIND})")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Column-level protection with a dynamic view
# MAGIC Executives are not granted `gold_bi_store_accuracy`, but a view can give them an alternative safe version of it. The store number and city are shown only to analysts and are masked for everyone else. The check is `is_account_group_member()` when the analyst role is a real group, or `current_user()` when running in demo mode with a stand-in user.

# COMMAND ----------

if ANALYST_KIND == "group":
    ANALYST_COND = f"is_account_group_member('{ANALYST_P}')"
elif ANALYST_P:
    ANALYST_COND = f"current_user() = '{ANALYST_P}'"
else:
    ANALYST_COND = "FALSE"

run(f"""
CREATE OR REPLACE VIEW {T('gold_bi_store_accuracy_secure')} AS
SELECT CASE WHEN {ANALYST_COND} THEN CAST(store_nbr AS STRING) ELSE 'restricted' END AS store,
       CASE WHEN {ANALYST_COND} THEN city ELSE NULL END AS city,
       state, store_type, wape, bias_pct, total_actual
FROM {T('gold_bi_store_accuracy')}
""")
if EXEC_P:
    safe(f"GRANT SELECT ON VIEW {T('gold_bi_store_accuracy_secure')} TO `{EXEC_P}`")
    print(results[-1])
display(spark.table(T("gold_bi_store_accuracy_secure")).limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Verify and evidence for the slides
# MAGIC Run `SHOW GRANTS` for the screenshot. To demonstrate the difference live, open a SQL editor as a user in each role (or ask a classmate) and run the same two queries: `SELECT * FROM ...gold_bi_kpis` works for both, while `SELECT * FROM ...gold_forecasts` or `...gold_bi_store_accuracy` is **denied** for executives.

# COMMAND ----------

print("Current user:", CURRENT_USER)
print("In analyst group?", spark.sql(f"SELECT is_account_group_member('{ANALYSTS}')").first()[0])
print("In exec group?   ", spark.sql(f"SELECT is_account_group_member('{EXECS}')").first()[0])
display(run(f"SHOW GRANTS ON SCHEMA {CATALOG}.{SCHEMA}"))
display(run(f"SHOW GRANTS ON TABLE {T('gold_bi_kpis')}"))
display(run(f"SHOW GRANTS ON TABLE {T('gold_bi_store_accuracy')}"))