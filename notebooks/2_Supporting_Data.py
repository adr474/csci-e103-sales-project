# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Favorita Supporting Data
# MAGIC
# MAGIC Prepare store details, holidays, oil prices, transaction counts, and future promotions for downstream joins and forecasting. Run all cells to refresh the Bronze and Silver tables in `final_sales_project_group_2.dev_oakley`.

# COMMAND ----------

dbutils.widgets.text("raw_path", "/Volumes/final_sales_project_group_2/dev_oakley/raw")
dbutils.widgets.text("dev_schema", "final_sales_project_group_2.dev_oakley")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Define the source schemas
# MAGIC
# MAGIC Keep the original CSV values in Bronze and assign explicit types in Silver. Each file has its own key. For example, transactions use date and store, and several holiday events can share a date.

# COMMAND ----------

from datetime import datetime, timezone

from pyspark.sql import functions as F

raw_path = dbutils.widgets.get("raw_path").strip().rstrip("/")
schema_parts = dbutils.widgets.get("dev_schema").strip().split(".")
if not raw_path or len(schema_parts) != 2 or not all(part.strip() for part in schema_parts):
    raise ValueError("Set raw_path to your CSV folder and dev_schema to your writable catalog.schema.")

dev_schema = ".".join("`" + part.strip().replace("`", "``") + "`" for part in schema_parts)
ingested_at = datetime.now(timezone.utc)
lineage = ["source_file", "ingested_at"]

datasets = {
    "stores": (
        {"store_nbr": "INT", "city": "STRING", "state": "STRING", "type": "STRING", "cluster": "INT"},
        ["store_nbr"],
        "store_nbr <= 0 OR cluster <= 0",
    ),
    "holidays_events": (
        {
            "date": "DATE", "type": "STRING", "locale": "STRING",
            "locale_name": "STRING", "description": "STRING", "transferred": "BOOLEAN",
        },
        ["date", "type", "locale", "locale_name", "description"],
        "false",
    ),
    "oil": (
        {"date": "DATE", "dcoilwtico": "DOUBLE"},
        ["date"],
        "isnan(dcoilwtico) OR abs(dcoilwtico) = CAST('Infinity' AS DOUBLE)",
    ),
    "transactions": (
        {"date": "DATE", "store_nbr": "INT", "transactions": "INT"},
        ["date", "store_nbr"],
        "store_nbr <= 0 OR transactions < 0",
    ),
    "test": (
        {"id": "BIGINT", "date": "DATE", "store_nbr": "INT", "family": "STRING", "onpromotion": "INT"},
        ["date", "store_nbr", "family"],
        "id < 0 OR store_nbr <= 0 OR onpromotion < 0",
    ),
}


def read_csv(name, columns):
    path = f"{raw_path}/{name}.csv"
    return (
        spark.read.schema(", ".join(f"`{column}` STRING" for column in columns))
        .option("header", "true")
        .option("enforceSchema", "false")
        .option("mode", "FAILFAST")
        .option("maxColumns", len(columns))
        .csv(path)
        .withColumn("source_file", F.lit(path))
        .withColumn("ingested_at", F.lit(ingested_at))
    )


def parse_columns(raw, fields):
    columns = []
    for name, data_type in fields.items():
        value = F.expr(f"try_cast(nullif(trim(`{name}`), '') AS {data_type})")
        if data_type == "DATE":
            value = F.when(F.col(name).rlike(r"^\d{4}-\d{2}-\d{2}$"), value)
        columns.append(value.alias(name))
    return raw.select(*columns, *lineage)


def validate(frame, name, key, invalid):
    counts = frame.agg(
        F.count("*").alias("rows"),
        F.countDistinct(F.struct(*key)).alias("keys"),
        F.count(F.when(F.expr(invalid), 1)).alias("invalid"),
    ).first()
    if not counts.rows or counts.invalid or counts.rows != counts.keys:
        raise ValueError(
            f"{name}: {counts.rows} rows, {counts.invalid} invalid, "
            f"{counts.keys} distinct keys for {key}."
        )
    return counts.rows


# COMMAND ----------

# MAGIC %md
# MAGIC ## Check keys and relationships
# MAGIC
# MAGIC I check required fields and unique keys before publishing. Preserve missing oil prices as nulls. I verify that transaction and promotion rows refer to known stores and that the unique forecast IDs match the submission template.

# COMMAND ----------

tables = {}
validation_results = []
for name, (fields, key, bad_values) in datasets.items():
    raw = read_csv(name, fields)
    silver = parse_columns(raw, fields)
    required = [f"`{column}` IS NULL" for column in fields if column != "dcoilwtico"]
    invalid = " OR ".join([*required, bad_values])
    count = validate(silver, name, key, invalid)
    if name == "oil":
        prices_entered = raw.where("trim(dcoilwtico) <> ''").count()
        if silver.where("dcoilwtico IS NOT NULL").count() != prices_entered:
            raise ValueError("oil.csv contains a non-numeric oil price.")
    tables[name] = (raw, silver, count)
    validation_results.append((name, count, ", ".join(key), "PASS"))

stores = tables["stores"][1].select("store_nbr")
for name in ("transactions", "test"):
    unknown = tables[name][1].select("store_nbr").join(stores, "store_nbr", "left_anti")
    if unknown.take(1):
        raise ValueError(f"{name}.csv contains a store absent from stores.csv.")

test = tables["test"][1]
test_count = validate(test, "test IDs", ["id"], "id IS NULL OR id < 0")
template_fields = {"id": "BIGINT", "sales": "DOUBLE"}
template = parse_columns(read_csv("sample_submission", template_fields), template_fields)
template_count = validate(template, "sample submission IDs", ["id"], "id IS NULL OR id < 0")
if template_count != test_count or template.select("id").join(test.select("id"), "id", "left_anti").take(1):
    raise ValueError("sample_submission.csv IDs must match test.csv IDs.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Publish and reconcile the tables
# MAGIC
# MAGIC Write both layers with the source path and ingestion time, then compare each saved table's count with its validated input. The submission template stays in the volume for the forecasting team.

# COMMAND ----------

published_counts = []
for name, (raw, silver, expected_count) in tables.items():
    for layer, frame in (("bronze", raw), ("silver", silver)):
        table = f"{dev_schema}.favorita_{name}_{layer}"
        frame.write.format("delta").mode("overwrite").saveAsTable(table)
        count = spark.table(table).count()
        if count != expected_count:
            raise RuntimeError(f"{table}: expected {expected_count} rows, found {count}.")
        print(f"{table}: {count:,} rows")
        published_counts.append((name, layer, expected_count, count, "PASS"))

missing_prices = tables["oil"][1].where("dcoilwtico IS NULL").count()
print(f"Missing oil prices retained: {missing_prices:,}")
print(f"Forecast IDs matched to sample submission: {test_count:,}")


# COMMAND ----------

# MAGIC %md
# MAGIC ## Validation and publication scorecard
# MAGIC
# MAGIC I show the validated keys, row counts and successful Bronze/Silver reconciliation for all five datasets.

# COMMAND ----------

display(spark.createDataFrame(validation_results, ["dataset", "validated_rows", "business_key", "status"]))
display(spark.createDataFrame(published_counts, ["dataset", "layer", "expected_rows", "actual_rows", "status"]))
display(spark.createDataFrame([
    ("Transaction stores matched", "PASS"),
    ("Forecast stores matched", "PASS"),
    ("Submission IDs matched", "PASS"),
    ("Forecast ID count", str(test_count)),
    ("Expected full forecast IDs", "28512"),
    ("Missing oil prices retained", str(missing_prices)),
], ["check", "result"]))


# COMMAND ----------

# MAGIC %md
# MAGIC ## Supporting table previews
# MAGIC
# MAGIC I inspect a sample of each published Silver dataset.

# COMMAND ----------

for name in datasets:
    print(f"Silver preview: {name}")
    display(spark.table(f"{dev_schema}.favorita_{name}_silver").limit(10))


# COMMAND ----------

# MAGIC %md
# MAGIC ## Store and holiday coverage
# MAGIC
# MAGIC Summarize store locations and holiday categories, including transferred events.

# COMMAND ----------

display(tables["stores"][1].groupBy("type").count().orderBy("type"))
display(tables["stores"][1].groupBy("state").count().orderBy(F.desc("count")))
display(tables["holidays_events"][1].groupBy("type", "locale", "transferred").count().orderBy("type", "locale", "transferred"))


# COMMAND ----------

# MAGIC %md
# MAGIC ## Oil and transaction trends
# MAGIC
# MAGIC Show oil price coverage and monthly transaction totals. Missing oil prices remain unchanged.

# COMMAND ----------

oil = tables["oil"][1]
display(oil.agg(F.min("date").alias("first_date"), F.max("date").alias("last_date"),
    F.count("dcoilwtico").alias("observed_prices"), F.round(F.avg("dcoilwtico"), 2).alias("average_price")))
display(oil.select("date", "dcoilwtico").orderBy("date"))
display(tables["transactions"][1].groupBy(F.date_trunc("month", "date").cast("date").alias("month"))
    .agg(F.sum("transactions").alias("total_transactions")).orderBy("month"))


# COMMAND ----------

# MAGIC %md
# MAGIC ## Forecast readiness
# MAGIC
# MAGIC Report future date coverage and daily promotion volume.

# COMMAND ----------

display(test.agg(F.min("date").alias("first_forecast_date"), F.max("date").alias("last_forecast_date"),
    F.countDistinct("date").alias("forecast_days"), F.countDistinct("store_nbr").alias("stores"),
    F.countDistinct("family").alias("families"), F.countDistinct("id").alias("forecast_ids")))
display(test.groupBy("date").agg(F.count("*").alias("forecast_rows"),
    F.sum("onpromotion").alias("products_on_promotion")).orderBy("date"))