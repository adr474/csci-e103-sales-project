# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 05 - Verify the pipeline and demo the Delta features
# MAGIC
# MAGIC **Potential demo order**
# MAGIC 1. Run 01_simulate_landing mode `initial`, then run 02, 03, 04.
# MAGIC 2. Run 01_simulate_landing mode `next`, run 02, 03, 04 only the new day flows through (see the run log).
# MAGIC 3. Run 02, 03, 04 again with no new files nothing changes (idempotent). Section C checks MERGE idempotency; compare run logs after actual reruns.
# MAGIC 4. Run 01_simulate_landing mode `correction`, run 02, 03, 04 to silver and gold update existing rows. Section B shows before/after.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %md
# MAGIC ## A Row counts per layer and recent run log

# COMMAND ----------

# Row count of every table across the layers (0 for tables not created yet), then the 30 latest log entries.
tables = ["bronze_train", "bronze_stores", "bronze_oil", "bronze_holidays_events", "bronze_transactions", "bronze_test",
          "silver_sales", "silver_transactions", "silver_stores", "silver_oil", "silver_holidays", "silver_test", "silver_holiday_store_day",
          "quarantine_rows", "gold_store_daily", "gold_family_daily", "gold_family_oil_corr", "gold_holiday_lift", "gold_store_monthly"]
display(spark.createDataFrame([(t, row_count(t)) for t in tables], "table string, rows long"))
display(spark.table("ops_run_log").orderBy(F.col("finished_ts").desc()).limit(30))

# COMMAND ----------

# MAGIC %md
# MAGIC ## B MERGE history and time travel (what changed when a correction arrived)
# MAGIC Notable benefits:   
# MAGIC **Late corrections work.** A revised file for an old day updates silver and gold rows in place; Delta history and time travel show the before/after.     
# MAGIC **Incremental gold via change data feed.** Gold does not rescan silver. It asks "which dates changed since version N?" and recomputes just those.

# COMMAND ----------

display(spark.sql("DESCRIBE HISTORY gold_store_daily")
        .select("version", "timestamp", "operation", "operationMetrics").limit(15))
# Find the most recent MERGE that updated rows (history is newest first), then use time travel to compare total_sales one version before and at that version, showing only rows that changed.
merges = [h for h in spark.sql("DESCRIBE HISTORY gold_store_daily").filter("operation = 'MERGE'").collect()
          if int(h["operationMetrics"].get("numTargetRowsUpdated", "0")) > 0]
if merges:
    v = merges[0]["version"]
    before = spark.sql(f"SELECT date, store_nbr, total_sales FROM gold_store_daily VERSION AS OF {v - 1}").alias("b")
    after = spark.sql(f"SELECT date, store_nbr, total_sales FROM gold_store_daily VERSION AS OF {v}").alias("a")
    display(before.join(after, ["date", "store_nbr"])
            .filter(F.col("b.total_sales") != F.col("a.total_sales"))
            .select("date", "store_nbr", F.col("b.total_sales").alias("before"), F.col("a.total_sales").alias("after"))
            .orderBy("date", "store_nbr"))
else:
    print("No MERGE with updates yet. Land a 'correction' (notebook 01) and rerun 02-04 to see one.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## C Idempotency: re-merging any step with identical data changes nothing

# COMMAND ----------

# Merge gold_store_daily into itself: every key matches and every hash is equal, so the hash-guarded MERGE must insert and update zero rows.
m = upsert("gold_store_daily", spark.table("gold_store_daily"), ["date", "store_nbr"])
print({k: m.get(k) for k in ["numTargetRowsInserted", "numTargetRowsUpdated", "numTargetRowsDeleted"]})
assert int(m.get("numTargetRowsInserted", 0)) == 0 and int(m.get("numTargetRowsUpdated", 0)) == 0, "MERGE was not idempotent"

# COMMAND ----------

# MAGIC %md
# MAGIC ## D Data quality assertions

# COMMAND ----------

# 1. No duplicate business keys in silver_sales.
dupes = spark.sql("""SELECT count(*) - count(DISTINCT date, store_nbr, family) AS d FROM silver_sales""").first()["d"]
assert dupes == 0, f"silver_sales has {dupes} duplicate keys"
# 2. Gold reconciles to silver: total sales match within a tiny relative tolerance (gold totals are rounded).
silver_total = spark.table("silver_sales").agg(F.sum("sales")).first()[0]
gold_total = spark.table("gold_store_daily").agg(F.sum("total_sales")).first()[0]
assert abs((silver_total or 0) - (gold_total or 0)) <= max(0.01, abs(silver_total or 0) * 1e-5), f"gold does not reconcile: {silver_total} vs {gold_total}"
# 3. Report (not fail on) sales rows whose store wasn't found in silver_stores.
unknown_store = spark.table("silver_sales").filter("region_group IS NULL").count()
print("silver rows with unknown store:", unknown_store)
print("OK: no duplicate keys, gold reconciles to silver")

# COMMAND ----------

# MAGIC %md
# MAGIC ## E Ingestion audit and quarantine reasons
# MAGIC Run 06_data_quality for granular checks. Repeat 02–04 manually to test actual reruns.

# COMMAND ----------

display(spark.table("ops_ingestion_audit").orderBy(F.col("recorded_ts").desc()).limit(20))
display(spark.table("quarantine_rows").groupBy("source_table", "reason").count().orderBy("source_table", "reason"))
display(spark.table("ops_watermarks").orderBy("source_table"))