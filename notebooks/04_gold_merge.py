# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 04 - Gold: incremental aggregates via Delta MERGE
# MAGIC This step performs incremental aggregations in the gold layer using Delta MERGE.
# MAGIC We only process new data since the last watermark, avoiding unnecessary recomputation.
# MAGIC The gold tables are upserted, never rebuilt, and contain key KPIs and insights.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %md
# MAGIC ## Wide feature view for the data scientists
# MAGIC One row per date × store × family with every enrichment attached. It
# MAGIC always reflects the latest silver data.

# COMMAND ----------

spark.sql("""
CREATE OR REPLACE VIEW gold_sales_enriched_v AS
SELECT s.date, s.store_nbr, s.family, s.sales, s.onpromotion,
       s.city, s.state, s.store_type, s.region_group,
       t.transactions,
       o.oil_price, o.is_imputed AS oil_is_imputed,
       COALESCE(h.is_holiday, false) AS is_holiday,
       COALESCE(h.is_event, false)   AS is_event,
       h.holiday_scope,
       dayofweek(s.date)             AS day_of_week,
       (dayofmonth(s.date) = 15 OR s.date = last_day(s.date)) AS is_payday
FROM silver_sales s
LEFT JOIN silver_transactions t ON s.date = t.date AND s.store_nbr = t.store_nbr
LEFT JOIN silver_oil o          ON s.date = o.date
LEFT JOIN silver_holiday_store_day h ON s.date = h.date AND s.store_nbr = h.store_nbr
""")

# COMMAND ----------

from functools import reduce

#Find which dates changed in a silver table since gold last processed it.
def changed_dates(src_table):
    wm_name = f"gold<-{src_table}"
    last = get_wm(wm_name)
    current = table_version(src_table)
    if last is not None and current <= last:
        return None, current, wm_name
    if last is None:
        df = spark.read.option("versionAsOf", current).table(src_table).select("date").distinct()
    else:
        df = (spark.read.option("readChangeFeed", "true").option("startingVersion", last + 1)
              .option("endingVersion", current).table(src_table)
              .filter(F.col("_change_type").isin("insert", "update_postimage", "update_preimage", "delete"))
              .select("date").distinct())
    return df, current, wm_name


d_sales, v_sales, wm_sales = changed_dates("silver_sales")
d_txn, v_txn, wm_txn = changed_dates("silver_transactions")
def dimension_changes(name, columns):
    wm = f"gold<-{name}"
    previous = get_wm(wm)
    current = table_version(name)
    latest = spark.read.option("versionAsOf", current).table(name).select(*columns)
    if previous == current:
        return None, current, wm
    if previous is None:
        return latest.select("date").distinct(), current, wm
    old = spark.read.option("versionAsOf", previous).table(name).select(*columns)
    dates = latest.exceptAll(old).union(old.exceptAll(latest)).select("date").distinct()
    return dates, current, wm


d_oil, v_oil, wm_oil = dimension_changes("silver_oil", ["date", "oil_price", "is_imputed"])
d_hol, v_hol, wm_hol = dimension_changes("silver_holiday_store_day", ["date", "store_nbr", "is_holiday", "is_event", "holiday_scope", "holiday_desc"])
watermarks = [(wm_sales, v_sales), (wm_txn, v_txn), (wm_oil, v_oil), (wm_hol, v_hol)]
parts = [d for d in (d_sales, d_txn, d_oil, d_hol) if d is not None]
# Backfill the new monthly aggregate on the first run even if the facts have not changed.
if any(not spark.catalog.tableExists(name) for name in ["gold_store_daily", "gold_family_daily", "gold_family_oil_corr", "gold_holiday_lift", "gold_store_monthly"]):
    parts.append(spark.read.option("versionAsOf", v_sales).table("silver_sales").select("date").distinct())
affected = reduce(lambda a, b: a.union(b), parts).distinct() if parts else None
if affected is None or affected.isEmpty():
    for wm, version in watermarks:
        set_wm(wm, version)
    log_run("gold", "SKIPPED", detail="no changed business dates")
    dbutils.notebook.exit("No new data - gold is up to date")
print("dates to (re)compute:", affected.count())

# COMMAND ----------

print("Schema:", SCHEMA)
print("Silver version:", v_sales)
print("Silver rows:", spark.table("silver_sales").count())
print("Affected dates:", affected.count())

print("Matching sales rows:",
      spark.table("silver_sales")
      .join(affected, "date", "left_semi").count())

# COMMAND ----------

# Keys, output column order, and hash columns for each gold table.
STORE_KEYS = ["date", "store_nbr"]
STORE_COLS = ["date", "store_nbr", "city", "state", "store_type", "region_group", "total_sales", "items_on_promo",
              "families_on_promo", "families_reported", "transactions", "sales_per_transaction", "oil_price",
              "is_holiday", "is_event", "holiday_scope", "holiday_desc", "is_payday", "_row_hash", "_updated_ts"]
STORE_HASH = [c for c in STORE_COLS if c not in STORE_KEYS + ["_row_hash", "_updated_ts"]]

FAM_KEYS = ["date", "family", "region_group"]
FAM_COLS = ["date", "family", "region_group", "total_sales", "items_on_promo", "stores_reporting", "oil_price",
            "_row_hash", "_updated_ts"]
FAM_HASH = ["total_sales", "items_on_promo", "stores_reporting", "oil_price"]

with tracked("gold_merge"):
    sales = spark.table("silver_sales").join(affected, "date", "left_semi")
    txn = spark.table("silver_transactions").select("date", "store_nbr", "transactions")
    oil = spark.table("silver_oil").select("date", "oil_price")
    hol = spark.table("silver_holiday_store_day").select("date", "store_nbr", "is_holiday", "is_event", "holiday_scope", "holiday_desc")

    print("Sales rows:", sales.count())

    # gold_store_daily: one row per store per day with sales, traffic, oil, holiday and payday context
    store_day = (sales.groupBy("date", "store_nbr", "city", "state", "store_type", "region_group").agg(
                    F.round(F.sum("sales"), 2).alias("total_sales"),          # rounding keeps the hash stable
                    F.sum("onpromotion").alias("items_on_promo"),
                    F.sum((F.col("onpromotion") > 0).cast("int")).alias("families_on_promo"),
                    F.count("*").alias("families_reported"))
                 .join(txn, STORE_KEYS, "left")
                 .join(oil, "date", "left")
                 .join(hol, STORE_KEYS, "left")
                 .withColumn("is_holiday", F.coalesce("is_holiday", F.lit(False)))
                 .withColumn("is_event", F.coalesce("is_event", F.lit(False)))
                 .withColumn("sales_per_transaction",
                             F.when(F.col("transactions") > 0, F.round(F.col("total_sales") / F.col("transactions"), 4)))
                 # public-sector wages are paid on the 15th and the last day of the month
                 .withColumn("is_payday", (F.dayofmonth("date") == 15) | (F.col("date") == F.last_day("date")))
                 .withColumn("_row_hash", row_hash(STORE_HASH))
                 .withColumn("_updated_ts", F.current_timestamp())
                 .select(*STORE_COLS))
    ensure_table("gold_store_daily", store_day, cluster_by=["date", "store_nbr"])
    m1 = upsert("gold_store_daily", store_day, STORE_KEYS)

    # gold_family_daily: one row per product family per day per region group
    fam_day = (sales.groupBy("date", "family", "region_group").agg(
                    F.round(F.sum("sales"), 2).alias("total_sales"),
                    F.sum("onpromotion").alias("items_on_promo"),
                    F.countDistinct("store_nbr").alias("stores_reporting"))
               .join(oil, "date", "left")
               .withColumn("_row_hash", row_hash(FAM_HASH))
               .withColumn("_updated_ts", F.current_timestamp())
               .select(*FAM_COLS))
    ensure_table("gold_family_daily", fam_day, cluster_by=["date", "family"])
    m2 = upsert("gold_family_daily", fam_day, FAM_KEYS)

    # insight tables: small global aggregates, recomputed from gold and upserted by key
    daily_family = (spark.table("gold_family_daily").groupBy("date", "family")
                    .agg(F.sum("total_sales").alias("sales"), F.max("oil_price").alias("oil_price"))
                    .filter("oil_price IS NOT NULL"))
    corr = (daily_family.groupBy("family")
            .agg(F.round(F.corr("sales", "oil_price"), 4).alias("corr_sales_oil"), F.count("*").alias("n_days"))
            .withColumn("_row_hash", row_hash(["corr_sales_oil", "n_days"]))
            .withColumn("_updated_ts", F.current_timestamp()))
    ensure_table("gold_family_oil_corr", corr)
    upsert("gold_family_oil_corr", corr, ["family"])
    # gold_holiday_lift: per store, average sales on holidays vs regular days and the % difference.
    lift = (spark.table("gold_store_daily").groupBy("store_nbr", "city", "state", "region_group")
            .agg(F.round(F.avg(F.when(F.col("is_holiday"), F.col("total_sales"))), 2).alias("avg_sales_holiday"),
                 F.round(F.avg(F.when(~F.col("is_holiday"), F.col("total_sales"))), 2).alias("avg_sales_regular"),
                 F.count("*").alias("n_days"))
            .withColumn("holiday_lift_pct", F.round((F.expr("try_divide(avg_sales_holiday, avg_sales_regular)") - 1) * 100, 2))
            .withColumn("_row_hash", row_hash(["avg_sales_holiday", "avg_sales_regular", "n_days"]))
            .withColumn("_updated_ts", F.current_timestamp()))
    ensure_table("gold_holiday_lift", lift)
    upsert("gold_holiday_lift", lift, ["store_nbr"])
    # Advance watermarks only after all gold writes succeeded; if anything above fails, the next run reprocesses the same changes (safe, because the MERGEs are idempotent).
    # Additional reporting grain: recompute complete affected months from Gold daily rows.
    months = affected.select(F.trunc("date", "MM").alias("month")).distinct()
    daily = spark.table("gold_store_daily").withColumn("month", F.trunc("date", "MM"))
    monthly = (daily.join(months, "month", "left_semi").groupBy("month", "store_nbr")
               .agg(F.round(F.sum("total_sales"), 2).alias("monthly_sales"),
                    F.sum("transactions").alias("monthly_transactions"),
                    F.round(F.avg("total_sales"), 2).alias("avg_daily_sales"),
                    F.count("*").alias("days_reported"))
               .withColumn("_row_hash", row_hash(["monthly_sales", "monthly_transactions", "avg_daily_sales", "days_reported"]))
               .withColumn("_updated_ts", F.current_timestamp()))
    ensure_table("gold_store_monthly", monthly, cluster_by=["month", "store_nbr"])
    m3 = upsert("gold_store_monthly", monthly, ["month", "store_nbr"])
    for name, m in [("gold_store_daily", m1), ("gold_family_daily", m2), ("gold_store_monthly", m3)]:
        log_run(name, "SUCCESS", rows_in=int(m.get("numSourceRows", 0)),
                rows_out=int(m.get("numTargetRowsInserted", 0)) + int(m.get("numTargetRowsUpdated", 0)),
                detail=f"inserted={m.get('numTargetRowsInserted')} updated={m.get('numTargetRowsUpdated')}")
        print(name, "inserted:", m.get("numTargetRowsInserted"), "updated:", m.get("numTargetRowsUpdated"))

    for wm, version in watermarks:
        set_wm(wm, version)

# COMMAND ----------

spark.sql("OPTIMIZE gold_store_daily")
spark.sql("OPTIMIZE gold_family_daily")