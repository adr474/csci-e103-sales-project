# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 02 - Bronze: raw files to Delta
# MAGIC This step takes the raw CSV files and loads them into bronze tables as strings, preserving the raw values.
# MAGIC We use a streaming approach that's safe to run daily, as it checkpoints which files have been processed.
# MAGIC Unexpected data is retained in Bronze as rescued data. Silver fact validation sends rejected records to quarantine.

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

def bronze_stats(t):
    name = f"bronze_{t}"
    if not spark.catalog.tableExists(name):
        return (0, 0, 0)
    r = spark.table(name).agg(F.count("*").alias("rows"),
        F.countDistinct("_source_file").alias("files"), F.count("_rescued_data").alias("rescued")).first()
    return (r["rows"], r["files"], r["rescued"])


with tracked("bronze_ingest"):
    before = {t: bronze_stats(t) for t in BRONZE_SOURCES}
    # One stream per source, sequential execution makes failures attributable to a dataset.
    for t, ddl in BRONZE_SOURCES.items():
        source_started = datetime.datetime.now()
        print(f"Ingesting {LANDING}/{t}")
        q = (bronze_stream(t, ddl).writeStream
             .option("checkpointLocation", f"{CHECKPOINTS}/bronze_{t}")
             .trigger(**TRIGGER)
             .toTable(f"{CATALOG}.{SCHEMA}.bronze_{t}"))
        q.awaitTermination()
        after = bronze_stats(t)
        new_rows, new_files, rescued = [a - b for a, b in zip(after, before[t])]
        log_run(f"bronze_{t}", "SUCCESS", rows_in=new_rows, rows_out=new_rows,
                detail=f"nonempty_files={new_files} rescued={rescued}", started=source_started)
        print(f"bronze_{t}: +{new_rows} rows, {new_files} new files, {rescued} rescued")
        audit = [(RUN_ID, t, new_files, new_rows, rescued,
                  (datetime.datetime.now() - source_started).total_seconds(), datetime.datetime.now())]
        spark.createDataFrame(audit, "run_id string, source_table string, files_processed long, rows_ingested long, rescued_rows long, duration_seconds double, recorded_ts timestamp").write.mode("append").saveAsTable("ops_ingestion_audit")

# COMMAND ----------

# MAGIC %md
# MAGIC This is daily-safe. The checkpoint remembers which files were ingested, so a rerun adds nothing.
# MAGIC Late or corrected files simply append as new bronze rows; silver resolves them with a keyed MERGE, (newest file wins).