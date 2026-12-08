# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 00 - Config and shared helpers
# MAGIC This file is imported by every notebook with `%run ./00_config`. It holds paths, the trigger setting, the run-log and
# MAGIC watermark tables, and the generic helpers (`ensure_table`, `upsert`, `quarantine`, `tracked`).
# MAGIC The project uses fixed paths. For isolated testing, change only SCHEMA below to a fresh dev_oakley_test name. Restore favorita before merging.
# MAGIC Running this notebook initializes the environment automatically, as in the original pipeline.

# COMMAND ----------

import datetime
import uuid
from contextlib import contextmanager
from pyspark.sql import functions as F, Window

CATALOG, SCHEMA, VOLUME = "final_sales_project_group_2", "favorita", "lakehouse"
# Primary state grouping retained from the original pipeline.
PRIMARY_STATE = "Pichincha"
TRIGGER = {"availableNow": True}

# Shared CSV files are read-only; only outputs and checkpoints follow SCHEMA.
BASE = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
KAGGLE_DIR = f"/Volumes/{CATALOG}/favorita/{VOLUME}/kaggle"
LANDING = f"{BASE}/landing"
CHECKPOINTS = f"{BASE}/_checkpoints"
SILVER_TRIGGER = {"once": True}  # Assignment: bounded Delta-to-Delta streaming.
# Preserve the original run_id widget. An old target_schema parameter must not silently route a test into the shared schema.
legacy_target = dbutils.widgets.getAll().get("target_schema", "").strip()
if legacy_target and legacy_target != SCHEMA:
    raise ValueError(f"Old target_schema={legacy_target!r} does not match SCHEMA={SCHEMA!r}. Remove the old widget/job parameter or change SCHEMA in 00_config.")
dbutils.widgets.text("run_id", "")
RUN_ID = dbutils.widgets.get("run_id") or str(uuid.uuid4())
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")
spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")
print(f"Target: {CATALOG}.{SCHEMA} | run_id={RUN_ID}")

# COMMAND ----------

# Operational tables: a run log (observability) and per-source watermarks (incremental gold)
spark.sql("""CREATE TABLE IF NOT EXISTS ops_run_log (
    run_id STRING, step STRING, status STRING, rows_in BIGINT, rows_out BIGINT,
    detail STRING, started_ts TIMESTAMP, finished_ts TIMESTAMP) USING DELTA""")
spark.sql("""CREATE TABLE IF NOT EXISTS ops_watermarks (
    source_table STRING, last_version BIGINT, updated_ts TIMESTAMP) USING DELTA""")
# Rows that fail validation are stored here as JSON instead of failing the pipeline.
spark.sql("""CREATE TABLE IF NOT EXISTS quarantine_rows (
    source_table STRING, reason STRING, payload STRING, ingest_ts TIMESTAMP, quarantined_ts TIMESTAMP) USING DELTA""")
spark.sql("""CREATE TABLE IF NOT EXISTS ops_ingestion_audit (
    run_id STRING, source_table STRING, files_processed BIGINT, rows_ingested BIGINT,
    rescued_rows BIGINT, duration_seconds DOUBLE, recorded_ts TIMESTAMP) USING DELTA""")


def row_count(name):
    """Return the number of rows in a table, or 0 if it doesn't exist yet (so first runs don't error)."""
    return spark.table(name).count() if spark.catalog.tableExists(name) else 0


def log_run(step, status, rows_in=None, rows_out=None, detail="", started=None):
    """Append one row to ops_run_log describing a pipeline step."""
    now = datetime.datetime.now()
    (spark.createDataFrame(
        [(RUN_ID, step, status, rows_in, rows_out, detail, started or now, now)],
        "run_id string, step string, status string, rows_in long, rows_out long, detail string, "
        "started_ts timestamp, finished_ts timestamp")
     .write.mode("append").saveAsTable(f"{CATALOG}.{SCHEMA}.ops_run_log"))


@contextmanager
def tracked(step):
    """Log SUCCESS/FAILED for a block of work, then re-raise so the Databricks job can retry / send an error alert."""
    t0 = datetime.datetime.now()
    try:
        yield
        log_run(step, "SUCCESS", started=t0)
    except Exception as e:
        log_run(step, "FAILED", detail=str(e)[:1000], started=t0)
        raise


def get_wm(name):
    """Return the last Delta version a consumer processed (from ops_watermarks), or None if never run."""
    r = spark.table("ops_watermarks").filter(F.col("source_table") == name).collect()
    return r[0]["last_version"] if r else None


def set_wm(name, version):
    """Store (insert or update) the last processed Delta version for a consumer in ops_watermarks."""
    spark.sql(f"""MERGE INTO ops_watermarks t
        USING (SELECT '{name}' AS source_table, {int(version)} AS last_version, current_timestamp() AS updated_ts) s
        ON t.source_table = s.source_table
        WHEN MATCHED THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *""")


def table_version(name):
    """Return the current (latest) Delta version number of a table from its history."""
    return spark.sql(f"DESCRIBE HISTORY {name} LIMIT 1").collect()[0]["version"]

# COMMAND ----------

def row_hash(cols):
    """Null-safe hash over business columns. MERGE only rewrites a row when its hash changed."""
    return F.sha2(F.concat_ws("||", *[F.coalesce(F.col(c).cast("string"), F.lit("<null>")) for c in cols]), 256)


def ensure_table(name, schema_df, cluster_by=None, cdf=False):
    """Create an empty Delta table from a DataFrame's schema (idempotent). Liquid clustering instead of partitioning: ~3M rows is too small for date partitions."""
    if spark.catalog.tableExists(name):
        return
    schema_df.limit(0).createOrReplaceTempView("_schema_tmp")
    cluster = f"CLUSTER BY ({', '.join(cluster_by)})" if cluster_by else ""
    props = "delta.autoOptimize.optimizeWrite = true" + (", delta.enableChangeDataFeed = true" if cdf else "")
    spark.sql(f"CREATE TABLE {name} USING DELTA {cluster} TBLPROPERTIES ({props}) AS SELECT * FROM _schema_tmp")


def upsert(target, source_df, keys, hash_col="_row_hash"):
    """Delta MERGE: insert new keys, update only keys whose content hash changed. Safe to re-run."""
    sess = source_df.sparkSession
    view = f"_src_{target}"
    source_df.createOrReplaceTempView(view)
    on = " AND ".join(f"t.{k} <=> s.{k}" for k in keys)
    qualified = f"{CATALOG}.{SCHEMA}.{target}"
    sess.sql(f"""MERGE INTO {qualified} t USING {view} s ON {on}
        WHEN MATCHED AND NOT (t.{hash_col} <=> s.{hash_col}) THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *""")
    return sess.sql(f"DESCRIBE HISTORY {qualified} LIMIT 1").collect()[0]["operationMetrics"]


def quarantine(bad_df, source_table, reason, raw_cols, reason_col=None):
    """Park rows that fail validation instead of failing the whole pipeline."""
    if bad_df.isEmpty():
        return
    sess = bad_df.sparkSession
    rejected = (bad_df.select(
        F.lit(source_table).alias("source_table"),
        (F.col(reason_col) if reason_col else F.lit(reason)).alias("reason"),
        F.to_json(F.struct(*raw_cols, "_source_file")).alias("payload"),
        F.col("_ingest_ts").alias("ingest_ts"),
        F.current_timestamp().alias("quarantined_ts"))
        .dropDuplicates(["source_table", "reason", "payload", "ingest_ts"]))
    rejected.createOrReplaceTempView("_quarantine_batch")
    sess.sql(f"""MERGE INTO {CATALOG}.{SCHEMA}.quarantine_rows t
        USING _quarantine_batch s
        ON t.source_table = s.source_table AND t.reason = s.reason
        AND t.payload <=> s.payload AND t.ingest_ts <=> s.ingest_ts
        WHEN NOT MATCHED THEN INSERT *""")