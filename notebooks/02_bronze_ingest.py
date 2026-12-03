# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Bronze: raw files to Delta
# MAGIC This step takes the raw CSV files and loads them into bronze tables as strings, preserving the raw values.
# MAGIC We use a streaming approach that's safe to run daily, as it checkpoints which files have been processed.
# MAGIC Anything that doesn't fit the expected schema gets parked in a quarantine table rather than failing the job.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

BRONZE_SOURCES = {
    "train": "id string, date string, store_nbr string, family string, sales string, onpromotion string",
    "test": "id string, date string, store_nbr string, family string, onpromotion string",
    "stores": "store_nbr string, city string, state string, type string, cluster string",
    "oil": "date string, dcoilwtico string",
    "holidays_events": "date string, type string, locale string, locale_name string, description string, transferred string",
    "transactions": "date string, store_nbr string, transactions string",
}

def bronze_stream(table, ddl):
    # Auto Loader stream for new CSV files
    return (spark.readStream.format("cloudFiles")
            .option("cloudFiles.format", "csv")
            .option("header", "true")
            .option("pathGlobFilter", "*.csv")
            .option("rescuedDataColumn", "_rescued_data")
            .schema(ddl)
            .load(f"{LANDING}/{table}")
            .withColumn("_source_file", F.col("_metadata.file_path"))
            .withColumn("_file_mod_ts", F.col("_metadata.file_modification_time"))
            .withColumn("_batch", F.regexp_extract(F.col("_metadata.file_path"), r"/d_([^/]+)/", 1))
            .withColumn("_ingest_ts", F.current_timestamp()))

# COMMAND ----------

with tracked("bronze_ingest"):
    before = {t: row_count(f"bronze_{t}") for t in BRONZE_SOURCES}
    # Start one append stream per source. Each has its own checkpoint, which records the files already. 
    queries = {
        t: (bronze_stream(t, ddl).writeStream
            .option("checkpointLocation", f"{CHECKPOINTS}/bronze_{t}")
            # TRIGGER (availableNow) processes only new files and then stops.
            .trigger(**TRIGGER)
            .toTable(f"bronze_{t}"))
        for t, ddl in BRONZE_SOURCES.items()
    }
    for q in queries.values():
        q.awaitTermination()

    for t in BRONZE_SOURCES:
        new_rows = row_count(f"bronze_{t}") - before[t]
        log_run(f"bronze_{t}", "SUCCESS", rows_in=new_rows, rows_out=new_rows)
        print(f"bronze_{t}: +{new_rows} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC This is daily-safe. The checkpoint remembers which files were ingested, so a rerun adds nothing.
# MAGIC Late or corrected files simply append as new bronze rows; silver resolves them with a keyed MERGE, (newest file wins).