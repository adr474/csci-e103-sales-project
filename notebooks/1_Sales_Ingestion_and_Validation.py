# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Favorita Sales Ingestion and Validation
# MAGIC
# MAGIC Prepared the historical sales from Kaggle's Store Sales competition. I use `train.csv` to initialize the Bronze, Silver, and rejects tables before starting the daily pipeline.
# MAGIC
# MAGIC Run all cells using the default widgets to read from `dev_oakley/raw` and write to `final_sales_project_group_2.dev_oakley`.

# COMMAND ----------

dbutils.widgets.text("train_csv_path", "/Volumes/final_sales_project_group_2/dev_oakley/raw/train.csv")
dbutils.widgets.text("dev_schema", "final_sales_project_group_2.dev_oakley")

# COMMAND ----------

from pyspark.sql import Window, functions as F

source_path = dbutils.widgets.get("train_csv_path").strip()
schema_parts = dbutils.widgets.get("dev_schema").strip().split(".")

if not source_path.endswith("/train.csv"):
    raise ValueError("Set train_csv_path to the full path to the Kaggle train.csv file.")
if len(schema_parts) != 2 or not all(part.strip() for part in schema_parts):
    raise ValueError("Set dev_schema to your writable catalog.schema.")

dev_schema = ".".join("`" + part.strip().replace("`", "``") + "`" for part in schema_parts)
bronze_table = f"{dev_schema}.favorita_sales_bronze"
silver_table = f"{dev_schema}.favorita_sales_silver"
rejects_table = f"{dev_schema}.favorita_sales_rejects"
daily_bronze = f"{dev_schema}.favorita_sales_daily_bronze"
daily_gold = f"{dev_schema}.favorita_sales_daily_gold"

if spark.catalog.tableExists(daily_gold) or (
    spark.catalog.tableExists(daily_bronze) and spark.table(daily_bronze).take(1)
):
    raise ValueError("The daily pipeline has started. Use it to update Silver.")

source_columns = ["id", "date", "store_nbr", "family", "sales", "onpromotion"]
lineage_columns = ["source_file", "ingested_at"]
business_key = ["date", "store_nbr", "family"]


def refresh_delta(frame, table):
    frame.write.format("delta").mode("overwrite").saveAsTable(table)


# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Bronze
# MAGIC
# MAGIC I verify the CSV structure and keep the six source fields as strings. I add the file path and ingestion time so each row can be traced back to its source.

# COMMAND ----------

source = (
    spark.read.schema(", ".join(f"{column} STRING" for column in source_columns))
    .option("header", "true")
    .option("enforceSchema", "false")
    .option("mode", "FAILFAST")
    .option("maxColumns", len(source_columns))
    .csv(source_path)
)
source_count = source.count()
if source_count == 0:
    raise ValueError("train.csv contains no sales rows.")

raw = (
    source.withColumn("source_file", F.lit(source_path))
    .withColumn("ingested_at", F.current_timestamp())
)
refresh_delta(raw, bronze_table)
bronze = spark.table(bronze_table)
bronze_count = bronze.count()
if bronze_count != source_count:
    raise RuntimeError(f"Expected {source_count} Bronze rows, found {bronze_count}.")



# COMMAND ----------

# MAGIC %md
# MAGIC ## Bronze inspection
# MAGIC
# MAGIC I preview the raw records and check the source schema before typing them.

# COMMAND ----------

print(f"Loaded {bronze_count:,} raw records from {source_path}")
bronze.printSchema()
display(bronze.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validate and type the sales records
# MAGIC
# MAGIC I use date, store, and product family as the unique sales key. Parsed the source fields, retain zero and fractional sales, and flag invalid values. When a valid key appears more than once, flag every row sharing that key so no record is selected arbitrarily.

# COMMAND ----------

iso_date = F.col("date").rlike(r"^\d{4}-\d{2}-\d{2}$")
typed = F.struct(
    F.expr("try_cast(id AS BIGINT)").alias("id"),
    F.when(iso_date, F.expr("try_cast(date AS DATE)")).alias("date"),
    F.expr("try_cast(store_nbr AS INT)").alias("store_nbr"),
    F.expr("nullif(trim(family), '')").alias("family"),
    F.expr("try_cast(sales AS DOUBLE)").alias("sales"),
    F.expr("try_cast(onpromotion AS INT)").alias("onpromotion"),
)

record_id = F.col("typed.id")
date = F.col("typed.date")
store = F.col("typed.store_nbr")
family = F.col("typed.family")
sales = F.col("typed.sales")
promotion = F.col("typed.onpromotion")

valid_key = date.isNotNull() & (store > 0) & family.isNotNull()
key_count = F.count("*").over(Window.partitionBy(date, store, family))
invalid_sales = sales.isNull() | F.isnan(sales) | (sales < 0) | (sales == float("inf"))

classified = bronze.withColumn("typed", typed).withColumn(
    "rejection_reasons",
    F.array_compact(
        F.array(
            F.when(record_id.isNull() | (record_id < 0), "invalid_id"),
            F.when(date.isNull(), "invalid_date"),
            F.when(store.isNull() | (store <= 0), "invalid_store"),
            F.when(family.isNull(), "missing_family"),
            F.when(invalid_sales, "invalid_sales"),
            F.when(promotion.isNull() | (promotion < 0), "invalid_onpromotion"),
            F.when(valid_key & (key_count > 1), "duplicate_business_key"),
        )
    ),
)
silver = classified.where(F.size("rejection_reasons") == 0).select("typed.*", *lineage_columns)
rejects = classified.where(F.size("rejection_reasons") > 0).select(
    *source_columns, *lineage_columns, "rejection_reasons"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Publish Silver and rejects
# MAGIC
# MAGIC Write rejected source rows with their validation reasons, then publish the valid, typed records to Silver. If all rows are rejected, the run stops before replacing Silver.

# COMMAND ----------

refresh_delta(rejects, rejects_table)
rejected_count = spark.table(rejects_table).count()
if rejected_count == bronze_count:
    raise ValueError(f"Every Bronze row was rejected. Inspect {rejects_table}.")

refresh_delta(silver, silver_table)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Reconcile the output
# MAGIC
# MAGIC Check that Silver keys are unique and that Silver plus rejected rows account for every Bronze row. For the full Kaggle file, I expect 3,000,888 source rows from January 1, 2013 through August 15, 2017. 

# COMMAND ----------

published = spark.table(silver_table)
summary = published.agg(
    F.count("*").alias("row_count"),
    F.countDistinct(F.struct(*business_key)).alias("distinct_keys"),
    F.min("date").alias("first_date"),
    F.max("date").alias("last_date"),
).first()

if not summary.row_count or summary.row_count + rejected_count != bronze_count:
    raise RuntimeError("Silver and rejected row counts do not reconcile to Bronze.")
if summary.row_count != summary.distinct_keys:
    raise RuntimeError("Silver has duplicate date, store, and family keys.")

print(f"Source: {source_count:,} | Bronze: {bronze_count:,}")
print(f"Silver: {summary.row_count:,} | Rejected: {rejected_count:,}")
print(f"Silver table: {silver_table}")
print(f"Silver date range: {summary.first_date} through {summary.last_date}")
if rejected_count:
    (
        spark.table(rejects_table)
        .select(F.explode("rejection_reasons").alias("reason"))
        .groupBy("reason")
        .count()
        .orderBy("reason")
        .show(truncate=False)
    )


# COMMAND ----------

# MAGIC %md
# MAGIC ## Data quality scorecard
# MAGIC
# MAGIC Report reconciliation, acceptance rate, rejected records and unique business keys.

# COMMAND ----------

display(spark.createDataFrame([
    ("Source rows", source_count),
    ("Bronze rows", bronze_count),
    ("Accepted rows", summary.row_count),
    ("Rejected rows", rejected_count),
    ("Unique Silver keys", summary.distinct_keys),
    ("Expected full dataset rows", 3000888),
], ["metric", "value"]))
print(f"Acceptance rate: {100 * summary.row_count / bronze_count:.2f}%")
print("Reconciliation: PASS | Unique business keys: PASS")
print(f"Full Kaggle row count: {'MATCH' if source_count == 3000888 else 'DIFFERENT (check source scope)'}")
display(spark.table(rejects_table).limit(20))


# COMMAND ----------

# MAGIC %md
# MAGIC ## Silver preview and sales profile
# MAGIC
# MAGIC I inspect the typed data and summarize coverage, sales units and promotions.

# COMMAND ----------

published.printSchema()
display(published.orderBy("date", "store_nbr", "family").limit(10))
display(published.agg(
    F.countDistinct("store_nbr").alias("stores"),
    F.countDistinct("family").alias("families"),
    F.countDistinct("date").alias("days"),
    F.round(F.sum("sales"), 2).alias("total_units"),
    F.round(F.avg("sales"), 2).alias("average_units"),
    F.count(F.when(F.col("sales") == 0, 1)).alias("zero_sales_rows"),
    F.count(F.when(F.col("onpromotion") > 0, 1)).alias("promoted_rows"),
))


# COMMAND ----------

# MAGIC %md
# MAGIC ## Monthly sales trend
# MAGIC
# MAGIC Summarize monthly sales for a Databricks line chart.

# COMMAND ----------

display(published.groupBy(F.date_trunc("month", "date").cast("date").alias("month"))
    .agg(F.round(F.sum("sales"), 2).alias("total_units"), F.sum("onpromotion").alias("products_on_promotion"))
    .orderBy("month"))


# COMMAND ----------

# MAGIC %md
# MAGIC ## Top product families and stores
# MAGIC
# MAGIC Identify the highest-volume product families and stores.

# COMMAND ----------

display(published.groupBy("family").agg(F.round(F.sum("sales"), 2).alias("total_units"))
    .orderBy(F.desc("total_units")).limit(10))
display(published.groupBy("store_nbr").agg(F.round(F.sum("sales"), 2).alias("total_units"))
    .orderBy(F.desc("total_units")).limit(10))