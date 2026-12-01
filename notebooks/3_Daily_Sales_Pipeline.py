# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Daily Sales Pipeline
# MAGIC
# MAGIC Load immutable daily CSV deliveries into append-only Delta Bronze. A checkpointed stream upserts Silver and recomputes the affected date and store totals for Gold.

# COMMAND ----------

dbutils.widgets.text("dev_schema", "final_sales_project_group_2.dev_oakley")
dbutils.widgets.text("daily_path", "/Volumes/final_sales_project_group_2/dev_oakley/raw/daily")
dbutils.widgets.text("checkpoint_path", "/Volumes/final_sales_project_group_2/dev_oakley/raw/_checkpoints/sales")
dbutils.widgets.dropdown("stream_trigger", "available_now", ["available_now", "once"])

# COMMAND ----------

import re
from datetime import date

from pyspark.sql import Window, functions as F

schema_parts = dbutils.widgets.get("dev_schema").strip().split(".")
daily_path = dbutils.widgets.get("daily_path").strip().rstrip("/")
checkpoint_path = dbutils.widgets.get("checkpoint_path").strip().rstrip("/")
trigger = dbutils.widgets.get("stream_trigger")
if len(schema_parts) != 2 or not all(part.strip() for part in schema_parts):
    raise ValueError("Set dev_schema to your writable catalog.schema.")
if not daily_path or not checkpoint_path or checkpoint_path == daily_path:
    raise ValueError("Set separate daily delivery and checkpoint paths.")
if trigger not in {"available_now", "once"}:
    raise ValueError("Choose available_now for Serverless or once on compatible compute.")

schema = ".".join("`" + part.strip().replace("`", "``") + "`" for part in schema_parts)
bronze = f"{schema}.favorita_sales_daily_bronze"
silver = f"{schema}.favorita_sales_silver"
gold = f"{schema}.favorita_sales_daily_gold"
fields = ["id", "date", "store_nbr", "family", "sales", "onpromotion"]
lineage = ["source_file", "ingested_at", "delivery_date"]
key = ["date", "store_nbr", "family"]
csv_schema = ", ".join(f"`{field}` STRING" for field in fields)

if not spark.catalog.tableExists(silver):
    raise ValueError("Run the historical sales notebook to initialize Silver first.")


def typed_sales(raw):
    iso_date = F.col("date").rlike(r"^\d{4}-\d{2}-\d{2}$")
    return raw.select(
        F.expr("try_cast(id AS BIGINT)").alias("id"),
        F.when(iso_date, F.expr("try_cast(date AS DATE)")).alias("date"),
        F.expr("try_cast(store_nbr AS INT)").alias("store_nbr"),
        F.expr("nullif(trim(family), '')").alias("family"),
        F.expr("try_cast(sales AS DOUBLE)").alias("sales"),
        F.expr("try_cast(onpromotion AS INT)").alias("onpromotion"),
        *lineage,
    )


def validate_delivery(raw, filename):
    invalid = F.expr("""
        id IS NULL OR id < 0 OR date IS NULL OR store_nbr IS NULL OR store_nbr <= 0
        OR family IS NULL OR sales IS NULL OR sales < 0 OR isnan(sales)
        OR sales = CAST('Infinity' AS DOUBLE) OR onpromotion IS NULL OR onpromotion < 0
    """)
    counts = typed_sales(raw).agg(
        F.count("*").alias("rows"),
        F.countDistinct(F.struct(*key)).alias("keys"),
        F.count(F.when(invalid, 1)).alias("invalid"),
    ).first()
    if not counts.rows or counts.invalid or counts.rows != counts.keys:
        raise ValueError(f"{filename}: {counts.rows} rows, {counts.invalid} invalid, {counts.keys} distinct keys.")
    return counts.rows


# COMMAND ----------

# MAGIC %md
# MAGIC ## Land new deliveries
# MAGIC
# MAGIC Accept one `sales_YYYY-MM-DD.csv` per delivery date with the same headers as `train.csv`. I validate each file before landing it. Corrections arrive in a new file with a later delivery date.

# COMMAND ----------

spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {bronze}
    ({csv_schema}, source_file STRING, ingested_at TIMESTAMP, delivery_date STRING)
    USING DELTA TBLPROPERTIES ('delta.appendOnly' = 'true')
""")

dbutils.fs.mkdirs(daily_path)
loaded_dates = {row.delivery_date for row in spark.table(bronze).select("delivery_date").distinct().collect()}
loaded_files = 0
loaded_rows = 0
delivery_log = []
bronze_before = spark.table(bronze).count()
silver_before = spark.table(silver).count()

for file in sorted(dbutils.fs.ls(daily_path), key=lambda item: item.name):
    if not file.name.endswith(".csv"):
        continue

    match = re.fullmatch(r"sales_([0-9]{4}-[0-9]{2}-[0-9]{2})[.]csv", file.name)
    if not match:
        raise ValueError(f"Invalid delivery filename {file.name}. Use sales_YYYY-MM-DD.csv.")
    delivery_date = date.fromisoformat(match.group(1)).isoformat()
    if delivery_date in loaded_dates:
        delivery_log.append((file.name, delivery_date, 0, "Already loaded"))
        continue

    raw = (
        spark.read.schema(csv_schema)
        .option("header", "true")
        .option("enforceSchema", "false")
        .option("mode", "FAILFAST")
        .option("maxColumns", len(fields))
        .csv(file.path)
        .withColumn("source_file", F.lit(file.path))
        .withColumn("ingested_at", F.current_timestamp())
        .withColumn("delivery_date", F.lit(delivery_date))
    )
    rows = validate_delivery(raw, file.name)
    raw.createOrReplaceTempView("oakley_delivery")
    spark.sql(f"""
        MERGE INTO {bronze} t USING oakley_delivery s ON t.delivery_date = s.delivery_date
        WHEN NOT MATCHED THEN INSERT *
    """)
    loaded_files += 1
    loaded_rows += rows
    delivery_log.append((file.name, delivery_date, rows, "Landed"))
    print(f"Landed {file.name} with {rows:,} rows.")

print(f"New deliveries: {loaded_files}")
print(f"New Bronze rows: {loaded_rows:,}")
if delivery_log:
    display(spark.createDataFrame(delivery_log, ["file", "delivery_date", "new_rows", "status"]))
else:
    print("No CSV deliveries found; historical Silver will still be used to initialize Gold.")


# COMMAND ----------

# MAGIC %md
# MAGIC ## Stream Silver and merge Gold
# MAGIC
# MAGIC I seed Gold from historical Silver. The stream then reads new Bronze rows from its checkpoint. Use the latest delivered row for each sales key and recalculate Gold totals only for the affected dates and stores.
# MAGIC
# MAGIC Select `once` on compute that supports Trigger.Once for the rubric demonstration. Use `available_now` on Serverless to process the backlog and stop.

# COMMAND ----------

metrics = """
    SUM(sales) AS total_units,
    SUM(onpromotion) AS products_on_promotion,
    COUNT(*) AS product_families
"""
spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {gold} USING DELTA AS
    SELECT date, store_nbr, {metrics}
    FROM {silver}
    GROUP BY date, store_nbr
""")


def merge_batch(batch, batch_id):
    if not batch.take(1):
        return

    session = batch.sparkSession
    print(f"Processing microbatch {batch_id}")
    latest = Window.partitionBy(*key).orderBy(F.desc("delivery_date"))
    (
        typed_sales(batch)
        .withColumn("delivery_rank", F.row_number().over(latest))
        .where("delivery_rank = 1")
        .drop("delivery_rank")
        .createOrReplaceTempView("oakley_latest_sales")
    )
    silver_columns = [*fields, "source_file", "ingested_at"]
    updates = ", ".join(f"{column} = s.{column}" for column in silver_columns)
    insert_columns = ", ".join(silver_columns)
    insert_values = ", ".join(f"s.{column}" for column in silver_columns)
    session.sql(f"""
        MERGE INTO {silver} t USING oakley_latest_sales s
        ON t.date = s.date AND t.store_nbr = s.store_nbr AND t.family = s.family
        WHEN MATCHED AND s.delivery_date >
            coalesce(regexp_extract(t.source_file, 'sales_([0-9-]{{10}})[.]csv$', 1), '')
        THEN UPDATE SET {updates}
        WHEN NOT MATCHED THEN INSERT ({insert_columns}) VALUES ({insert_values})
    """)
    session.sql(f"""
        MERGE INTO {gold} t USING (
            SELECT date, store_nbr, {metrics}
            FROM {silver}
            LEFT SEMI JOIN (SELECT DISTINCT date, store_nbr FROM oakley_latest_sales) changed
            USING (date, store_nbr)
            GROUP BY date, store_nbr
        ) s ON t.date = s.date AND t.store_nbr = s.store_nbr
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
    """)


writer = (
    spark.readStream.table(bronze).writeStream
    .option("checkpointLocation", checkpoint_path)
    .foreachBatch(merge_batch)
)
if trigger == "once":
    writer = writer.trigger(once=True)
else:
    writer = writer.trigger(availableNow=True)

print(f"Streaming trigger: {trigger} | Checkpoint: {checkpoint_path}")
query = writer.start()
query.awaitTermination()
print(f"Daily run complete. Gold reporting table: {gold}")


# COMMAND ----------

# MAGIC %md
# MAGIC ## Daily run scorecard
# MAGIC
# MAGIC I compare row counts before and after the run and show how many new records reached Bronze.

# COMMAND ----------

bronze_after = spark.table(bronze).count()
silver_after = spark.table(silver).count()
gold_after = spark.table(gold).count()

display(spark.createDataFrame([
    ("Daily Bronze rows before", bronze_before),
    ("Daily Bronze rows after", bronze_after),
    ("New delivery files", loaded_files),
    ("New delivery rows", loaded_rows),
    ("Silver rows before", silver_before),
    ("Silver rows after", silver_after),
    ("Net new Silver keys", silver_after - silver_before),
    ("Gold date-store rows", gold_after),
], ["metric", "value"]))
if bronze_after - bronze_before != loaded_rows:
    raise RuntimeError("Daily Bronze row count does not reconcile to landed deliveries.")
print("Daily Bronze reconciliation: PASS")


# COMMAND ----------

# MAGIC %md
# MAGIC ## Delivery history and recent records
# MAGIC
# MAGIC Show landed file history and the most recent Bronze records, including their ingestion timestamps.

# COMMAND ----------

display(spark.table(bronze).groupBy("delivery_date", "source_file")
    .agg(F.count("*").alias("rows"), F.max("ingested_at").alias("ingested_at"))
    .orderBy(F.desc("delivery_date")))
display(spark.table(bronze).orderBy(F.desc("delivery_date")).limit(10))
display(spark.table(silver).orderBy(F.desc("date"), "store_nbr", "family").limit(10))


# COMMAND ----------

# MAGIC %md
# MAGIC ## Gold reconciliation
# MAGIC
# MAGIC Compare Gold against independently aggregated Silver totals for every date and store.

# COMMAND ----------

expected = spark.table(silver).groupBy("date", "store_nbr").agg(
    F.sum("sales").alias("expected_units"),
    F.sum("onpromotion").alias("expected_promotions"),
    F.count("*").alias("expected_families"),
)
actual = spark.table(gold)
differences = expected.join(actual, ["date", "store_nbr"], "full").where(
    F.col("expected_families").isNull() | F.col("product_families").isNull()
    | (F.col("expected_families") != F.col("product_families"))
    | (F.col("expected_promotions") != F.col("products_on_promotion"))
    | (F.abs(F.col("expected_units") - F.col("total_units")) >
       F.greatest(F.lit(0.000001), F.abs(F.col("expected_units")) * F.lit(0.000000001)))
)
mismatch_count = differences.count()
duplicate_gold_keys = actual.groupBy("date", "store_nbr").count().where("count > 1").count()
display(spark.createDataFrame([
    ("Mismatched date-store totals", mismatch_count),
    ("Duplicate Gold keys", duplicate_gold_keys),
], ["check", "issues"]))
if mismatch_count or duplicate_gold_keys:
    display(differences.limit(20))
    raise RuntimeError("Gold reconciliation failed. Inspect the differences above.")
print("Gold reconciliation: PASS")


# COMMAND ----------

# MAGIC %md
# MAGIC ## Gold reporting preview
# MAGIC
# MAGIC Show recent store totals, the last 30 available sales days and the top stores by total sales units.

# COMMAND ----------

display(actual.orderBy(F.desc("date"), "store_nbr").limit(20))
recent_days = actual.groupBy("date").agg(F.round(F.sum("total_units"), 2).alias("total_units"),
    F.sum("products_on_promotion").alias("products_on_promotion"))
display(recent_days.orderBy(F.desc("date")).limit(30).orderBy("date"))
display(actual.groupBy("store_nbr").agg(F.round(F.sum("total_units"), 2).alias("total_units"))
    .orderBy(F.desc("total_units")).limit(10))