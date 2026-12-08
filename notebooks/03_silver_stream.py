# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 03 - Silver: clean, conform, join, stream Delta to Delta
# MAGIC In this step, we process the bronze data into silver tables by:
# MAGIC 1. Cleaning and conforming the data (e.g., handling nulls, converting types)
# MAGIC 2. Joining reference dimensions (stores, oil, holidays) to enrich the data
# MAGIC 3. Streaming data from bronze to silver with a change data feed
# MAGIC 4. Validating and de-duplicating data, with bad rows going to a quarantine table

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1 - Reference dimensions

# COMMAND ----------

def latest_per_key(df, keys):
    # Keep one row per key: the one from the most recently modified file (ties broken by latest ingest time).
    w = Window.partitionBy(*keys).orderBy(F.col("_file_mod_ts").desc(), F.col("_ingest_ts").desc(), F.col("_source_file").desc())
    return df.withColumn("_rn", F.row_number().over(w)).filter("_rn = 1").drop("_rn")

# COMMAND ----------

with tracked("silver_dimensions"):
    # stores
    stores = (latest_per_key(spark.table("bronze_stores"), ["store_nbr"])
              .select(F.expr("try_cast(store_nbr AS INT)").alias("store_nbr"),
                      F.trim("city").alias("city"),
                      F.trim("state").alias("state"),
                      F.col("type").alias("store_type"),
                      F.expr("try_cast(cluster AS INT)").alias("cluster"))
              .filter("store_nbr IS NOT NULL AND store_nbr > 0")
              .withColumn("region_group",
                          F.when(F.col("state") == PRIMARY_STATE, F.lit(PRIMARY_STATE.upper()))
                           .otherwise(F.lit(f"NON_{PRIMARY_STATE.upper()}"))))
    stores.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("silver_stores")

    # oil: continuous calendar + forward fill (back fill only for leading gaps)
    oil_raw = (latest_per_key(spark.table("bronze_oil"), ["date"])
               .select(F.expr("try_cast(date AS DATE)").alias("date"), F.expr("try_cast(dcoilwtico AS DOUBLE)").alias("oil_price_raw"))
               .filter("date IS NOT NULL"))
    b = oil_raw.agg(F.min("date").alias("lo"), F.max("date").alias("hi")).first()
    if b["lo"] is None or b["hi"] is None:
        raise ValueError("No valid oil dates in Bronze; check the landing date range and oil.csv")
    calendar = spark.sql(f"SELECT explode(sequence(DATE'{b['lo']}', DATE'{b['hi']}', INTERVAL 1 DAY)) AS date")
    w_ff = Window.orderBy("date").rowsBetween(Window.unboundedPreceding, 0)
    w_bf = Window.orderBy("date").rowsBetween(0, Window.unboundedFollowing)
    oil = (calendar.join(oil_raw, "date", "left")
           .withColumn("oil_price", F.coalesce(F.last("oil_price_raw", True).over(w_ff),
                                               F.first("oil_price_raw", True).over(w_bf)))
           .withColumn("is_imputed", F.col("oil_price_raw").isNull())
           .select("date", "oil_price", "is_imputed"))
    oil.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("silver_oil")

    # holidays, then scoped to stores
    hol = (latest_per_key(spark.table("bronze_holidays_events"), ["date", "type", "locale", "locale_name", "description"])
           .select(F.expr("try_cast(date AS DATE)").alias("date"),
                   F.col("type").alias("holiday_type"), "locale", "locale_name", "description",
                   (F.lower(F.trim("transferred")) == "true").alias("transferred"))
           .filter("date IS NOT NULL")
           .dropDuplicates(["date", "holiday_type", "locale", "locale_name", "description"])
           .withColumn("is_day_off", F.col("holiday_type").isin("Holiday", "Transfer", "Additional", "Bridge")
                                     & ~F.col("transferred"))
           .withColumn("is_event", F.col("holiday_type") == "Event"))
    hol.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("silver_holidays")
    # Expand each holiday to the stores it affects: National means every store, Regional means stores in the state, Local means stores in that city.
    st = spark.table("silver_stores").alias("s")
    h = hol.filter("is_day_off OR is_event").alias("h")
    scoped = (h.join(st,
                     (F.col("h.locale") == "National")
                     | ((F.col("h.locale") == "Regional") & (F.col("h.locale_name") == F.col("s.state")))
                     | ((F.col("h.locale") == "Local") & (F.col("h.locale_name") == F.col("s.city"))),
                     "inner")
              .select(F.col("h.date").alias("date"), F.col("s.store_nbr").alias("store_nbr"),
                      F.col("h.locale").alias("locale"), F.col("h.description").alias("description"),
                      F.col("h.is_day_off").alias("is_holiday"), F.col("h.is_event").alias("is_event"))
              .withColumn("scope_rank", F.when(F.col("locale") == "Local", 3)
                                         .when(F.col("locale") == "Regional", 2).otherwise(1)))
    # Collapse to one row per date x store: flags are true if any holiday/event applies
    holiday_store_day = (scoped.groupBy("date", "store_nbr").agg(
        F.max(F.col("is_holiday").cast("int")).cast("boolean").alias("is_holiday"),
        F.max(F.col("is_event").cast("int")).cast("boolean").alias("is_event"),
        F.max_by("locale", F.struct("scope_rank", "locale", "description")).alias("holiday_scope"),
        F.max_by("description", F.struct("scope_rank", "locale", "description")).alias("holiday_desc")))
    holiday_store_day.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("silver_holiday_store_day")

    # test keys (static, needed later by the model scoring step)
    (spark.table("bronze_test")
     .select(F.expr("try_cast(id AS BIGINT)").alias("id"), F.expr("try_cast(date AS DATE)").alias("date"),
              F.expr("try_cast(store_nbr AS INT)").alias("store_nbr"), "family",
              F.expr("try_cast(onpromotion AS INT)").alias("onpromotion"))
     .dropDuplicates(["date", "store_nbr", "family"])
     .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("silver_test"))

for t in ["silver_stores", "silver_oil", "silver_holidays", "silver_holiday_store_day", "silver_test"]:
    print(t, row_count(t))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2 - Fact tables (streamed bronze to silver with MERGE)

# COMMAND ----------

# Final column order of silver_sales, the columns whose change should trigger an update,
SALES_COLS = ["date", "store_nbr", "family", "sales", "onpromotion", "city", "state", "store_type",
              "region_group", "source_batch", "_row_hash", "_silver_ts"]
SALES_HASH = ["sales", "onpromotion", "city", "state", "store_type", "region_group"]
RAW_SALES = ["id", "date", "store_nbr", "family", "sales", "onpromotion", "_rescued_data"]
# Create the fact tables once, clustered on the common filter columns and with Change Data Feed, this is so 04_gold_merge can read only changed rows
ensure_table(
    "silver_sales",
    spark.createDataFrame([], "date date, store_nbr int, family string, sales double, onpromotion int, "
                              "city string, state string, store_type string, region_group string, "
                              "source_batch string, _row_hash string, _silver_ts timestamp"),
    cluster_by=["date", "store_nbr"], cdf=True)   # change data feed -> gold only reprocesses what changed

ensure_table(
    "silver_transactions",
    spark.createDataFrame([], "date date, store_nbr int, transactions int, source_batch string, "
                              "_row_hash string, _silver_ts timestamp"),
    cluster_by=["date", "store_nbr"], cdf=True)

# Safety net behind the quarantine logic: Delta rejects any write that violates these.
for name, expr in {"sales_nonneg": "sales >= 0", "promo_nonneg": "onpromotion >= 0"}.items():
    try:
        spark.sql(f"ALTER TABLE silver_sales ADD CONSTRAINT {name} CHECK ({expr})")
    except Exception as e:
        print(f"constraint {name}: already present or not applied ({type(e).__name__})")


def process_sales(batch_df, batch_id):
    # foreachBatch handler for bronze_train to silver_sales. Runs once per streaming micro-batch.
    sess = batch_df.sparkSession
    typed = (batch_df
             .withColumn("d", F.expr("try_cast(date AS DATE)"))
             .withColumn("n", F.expr("try_cast(store_nbr AS INT)"))
             .withColumn("s", F.expr("try_cast(sales AS DOUBLE)"))
             .withColumn("p", F.expr("try_cast(onpromotion AS INT)")))
    bad_key = (F.col("d").isNull() | F.col("n").isNull() | (F.col("n") <= 0)
               | F.col("family").isNull() | (F.trim("family") == ""))
    bad_sales = (F.col("s").isNull() | F.isnan("s") | (F.col("s") < 0) | (F.col("s") == float("inf")))
    bad_promo = (F.coalesce(F.col("p") < 0, F.lit(False)) |
                 (F.col("onpromotion").isNotNull() & (F.trim("onpromotion") != "") & F.col("p").isNull()))
    reasons = [(F.col("_rescued_data").isNotNull(), "rescued schema data"),
               (bad_key, "invalid business key"), (bad_sales, "invalid sales"), (bad_promo, "invalid promotion")]
    reason = F.when(reasons[0][0], reasons[0][1])
    for condition, label in reasons[1:]:
        reason = reason.when(condition, label)
    typed = typed.withColumn("_reject_reason", reason)
    is_bad = F.col("_reject_reason").isNotNull()
    quarantine(typed.filter(is_bad), "bronze_train", "invalid record", RAW_SALES, reason_col="_reject_reason")

    stores = sess.table(f"{CATALOG}.{SCHEMA}.silver_stores").select("store_nbr", "city", "state", "store_type", "region_group")
    newest = Window.partitionBy("d", "n", "family").orderBy(F.col("_file_mod_ts").desc(), F.col("_ingest_ts").desc(), F.col("_source_file").desc())
    src = (typed.filter(~is_bad)
           .withColumn("_rn", F.row_number().over(newest)).filter("_rn = 1")
           .select(F.col("d").alias("date"), F.col("n").alias("store_nbr"), "family",
                   F.col("s").alias("sales"), F.coalesce(F.col("p"), F.lit(0)).alias("onpromotion"),
                   F.col("_batch").alias("source_batch"))
           .join(stores, "store_nbr", "left")
           .withColumn("_row_hash", row_hash(SALES_HASH))
           .withColumn("_silver_ts", F.current_timestamp())
           .select(*SALES_COLS))
    upsert("silver_sales", src, ["date", "store_nbr", "family"])


TXN_COLS = ["date", "store_nbr", "transactions", "source_batch", "_row_hash", "_silver_ts"]
RAW_TXN = ["date", "store_nbr", "transactions", "_rescued_data"]


def process_transactions(batch_df, batch_id):
    # foreachBatch handler for bronze_transactions -> silver_transactions.
    typed = (batch_df
             .withColumn("d", F.expr("try_cast(date AS DATE)"))
             .withColumn("n", F.expr("try_cast(store_nbr AS INT)"))
             .withColumn("t", F.expr("try_cast(transactions AS INT)")))
    is_bad = (F.col("d").isNull() | F.col("n").isNull() | (F.col("n") <= 0) | F.col("t").isNull()
              | F.coalesce(F.col("t") < 0, F.lit(False)) | F.col("_rescued_data").isNotNull())
    quarantine(typed.filter(is_bad), "bronze_transactions", "null key / unparseable / negative value", RAW_TXN)

    newest = Window.partitionBy("d", "n").orderBy(F.col("_file_mod_ts").desc(), F.col("_ingest_ts").desc(), F.col("_source_file").desc())
    src = (typed.filter(~is_bad)
           .withColumn("_rn", F.row_number().over(newest)).filter("_rn = 1")
           .select(F.col("d").alias("date"), F.col("n").alias("store_nbr"),
                   F.col("t").alias("transactions"), F.col("_batch").alias("source_batch"))
           .withColumn("_row_hash", row_hash(["transactions"]))
           .withColumn("_silver_ts", F.current_timestamp())
           .select(*TXN_COLS))
    upsert("silver_transactions", src, ["date", "store_nbr"])


def run_stream(source, processor, name):
    # Incrementally stream a bronze Delta table through a foreachBatch processor and wait for it to finish.
    q = (spark.readStream.table(f"{CATALOG}.{SCHEMA}.{source}")
         .writeStream.foreachBatch(processor)
         .option("checkpointLocation", f"{CHECKPOINTS}/{name}")
         .trigger(**SILVER_TRIGGER)
         .start())
    q.awaitTermination()
    print(f"{name}: completed with trigger {SILVER_TRIGGER}")

# COMMAND ----------

with tracked("silver_facts"):
    s_before, t_before, q_before = row_count("silver_sales"), row_count("silver_transactions"), row_count("quarantine_rows")
    run_stream("bronze_train", process_sales, "silver_sales")
    run_stream("bronze_transactions", process_transactions, "silver_transactions")
    log_run("silver_sales", "SUCCESS", rows_in=row_count("bronze_train"), rows_out=row_count("silver_sales") - s_before)
    log_run("silver_transactions", "SUCCESS", rows_in=row_count("bronze_transactions"),
            rows_out=row_count("silver_transactions") - t_before)
    print("silver_sales net new rows:", row_count("silver_sales") - s_before)
    print("silver_transactions net new rows:", row_count("silver_transactions") - t_before)
    print("rows sent to quarantine:", row_count("quarantine_rows") - q_before)

# COMMAND ----------

# Liquid clustering on compact small files
for t in ["silver_sales", "silver_transactions"]:
    spark.sql(f"OPTIMIZE {t}")