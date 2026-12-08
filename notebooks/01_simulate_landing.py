# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 01 - Simulate daily file arrivals
# MAGIC We're replaying the Kaggle dump as if new files arrived daily to demonstrate a daily-refresh pipeline.
# MAGIC The pipeline can handle different scenarios:
# MAGIC - `initial`: Land all historical data up to a specified end date plus the stores, test, and holiday files
# MAGIC - `next`: Land the next calendar day of train, transactions, and oil files
# MAGIC - `correction`: Re-land the latest day with revised sales for stores 1-5 (to show how updates work)
# MAGIC - `all`: Land the initial history followed by all remaining days

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

print(f"Source: {KAGGLE_DIR}")
print(f"Landing: {LANDING}")
required = {"train.csv", "test.csv", "stores.csv", "oil.csv", "holidays_events.csv", "transactions.csv"}
source_files = {f.name.rstrip("/") for f in dbutils.fs.ls(KAGGLE_DIR)}
missing = required - source_files
assert not missing, f"Missing source files in {KAGGLE_DIR}: {sorted(missing)}"
dbutils.fs.mkdirs(LANDING)

# COMMAND ----------

# DBTITLE 1,Cell 4
import re

dbutils.widgets.dropdown("mode", "initial", ["initial", "next", "correction", "all", "duplicate", "invalid", "oil_correction", "late"])
dbutils.widgets.text("history_end", "2017-07-31")
dbutils.widgets.text("history_start", "2013-01-01")
dbutils.widgets.text("delivery_id", "demo1")
dbutils.widgets.text("correction_date", "")
MODE = dbutils.widgets.get("mode")
HISTORY_END = dbutils.widgets.get("history_end")
LAST_DAY = "2017-08-15"   # last date in Kaggle's train.csv
HISTORY_START = dbutils.widgets.get("history_start")
DELIVERY_ID = dbutils.widgets.get("delivery_id")
if not re.fullmatch(r"[A-Za-z0-9_-]+", DELIVERY_ID):
    raise ValueError("Invalid delivery_id")
if not (datetime.date.fromisoformat(HISTORY_START) <= datetime.date.fromisoformat(HISTORY_END) <= datetime.date.fromisoformat(LAST_DAY)):
    raise ValueError("Invalid history range")


def read_raw(name):
    # Keep everything as string for now we'll do type conversions in the silver layer
    return spark.read.option("header", True).csv(f"{KAGGLE_DIR}/{name}.csv")

def land(df, table, folder):
    # Auto Loader expects immutable files. Never overwrite an existing delivery.
    parent = f"{LANDING}/{table}"
    dbutils.fs.mkdirs(parent)
    path = f"{parent}/d_{folder}"
    existing = {f.name.rstrip("/") for f in dbutils.fs.ls(parent)}
    if f"d_{folder}" in existing:
        entries = {f.name for f in dbutils.fs.ls(path)}
        if "_DELIVERY_COMPLETE" not in entries and "_SUCCESS" not in entries:
            raise RuntimeError(f"Incomplete delivery: {path}; investigate before retrying")
        print(f"Already landed: {table}/{folder}")
        return
    df.coalesce(1).write.mode("error").option("header", True).csv(path)
    dbutils.fs.put(f"{path}/_DELIVERY_COMPLETE", "complete", False)
    print(f"Landed {table}/{folder}")

def last_landed_day():
    # Return the most recent daily folder (YYYY-MM-DD) landed for train, or HISTORY_END if none yet.
    # Only advance past dates delivered for all three daily-changing sources.
    completed = []
    for table in ["train", "transactions", "oil"]:
        parent = f"{LANDING}/{table}"
        dbutils.fs.mkdirs(parent)
        names = [f.name.rstrip("/") for f in dbutils.fs.ls(parent)]
        days = set()
        for name in names:
            if re.fullmatch(r"d_\d{4}-\d{2}-\d{2}", name):
                entries = {f.name for f in dbutils.fs.ls(f"{parent}/{name}")}
                if "_DELIVERY_COMPLETE" in entries or "_SUCCESS" in entries:
                    days.add(name[2:])
        completed.append(days)
    days = sorted(set.intersection(*completed))
    return days[-1] if days else HISTORY_END

def land_initial():
    # Land the first full load: reference files in full, and fact files up to and including HISTORY_END.
    land(read_raw("stores"), "stores", "initial")
    land(read_raw("test"), "test", "initial")
    land(read_raw("holidays_events"), "holidays_events", "initial")
    for t in ["train", "transactions", "oil"]:
        land(read_raw(t).filter(F.col("date").between(HISTORY_START, HISTORY_END)), t, "initial")
    print(f"Landed initial history up to {HISTORY_END}")

def land_day(day):
    # Land one day's slice of the three daily-changing files (train, transactions, oil).
    for t in ["train", "transactions", "oil"]:
        land(read_raw(t).filter(F.col("date") == day), t, day)
    print(f"Landed {day}")

def land_next():
    # Refuse to advance without all initial source folders.
    for t in ["train", "transactions", "oil", "stores", "test", "holidays_events"]:
        entries = {f.name.rstrip("/") for f in dbutils.fs.ls(f"{LANDING}/{t}")}
        if "d_initial" not in entries:
            raise RuntimeError(f"Run initial landing first: missing {t}/d_initial")
    # Land the day after the last landed one. Returns that day, or None once the source data runs out.
    day = (datetime.date.fromisoformat(last_landed_day()) + datetime.timedelta(days=1)).isoformat()
    if day > LAST_DAY:
        print("No more source data to replay.")
        return None
    land_day(day)
    return day

def land_correction():
    # Simulate a late correction: re-send the latest day's train rows for stores 1-5 with sales +10%.
    day = last_landed_day()
    fixed = (read_raw("train")
             .filter((F.col("date") == day) & F.col("store_nbr").isin("1", "2", "3", "4", "5"))
             .withColumn("sales", (F.col("sales").cast("double") * 1.10).cast("string")))
    land(fixed, "train", f"{day}-correction-{DELIVERY_ID}")
    print(f"Landed a +10% sales correction for stores 1-5 on {day}")

def selected_day():
    day = dbutils.widgets.get("correction_date").strip() or last_landed_day()
    if not (datetime.date.fromisoformat(HISTORY_START) <= datetime.date.fromisoformat(day) <= datetime.date.fromisoformat(last_landed_day())):
        raise ValueError("Choose an already landed date")
    return day


def land_duplicate():
    # Resend the current Silver business values, not an obsolete original revision.
    current = (spark.table("silver_sales").filter(F.col("date") == selected_day())
               .selectExpr("'0' AS id", "CAST(date AS STRING) AS date", "CAST(store_nbr AS STRING) AS store_nbr",
                           "family", "CAST(sales AS STRING) AS sales", "CAST(onpromotion AS STRING) AS onpromotion"))
    if current.isEmpty():
        raise ValueError("No Silver sales for duplicate delivery")
    land(current, "train", f"{selected_day()}-duplicate-{DELIVERY_ID}")


def land_invalid():
    bad = spark.createDataFrame([
        ("-1", "not-a-date", "1", "GROCERY I", "10", "0"),
        ("-2", selected_day(), "1", "GROCERY I", "-10", "0"),
        ("-3", selected_day(), "0", "GROCERY I", "10", "0"),
        ("-4", selected_day(), "1", "GROCERY I", "NaN", "bad")
    ], "id string, date string, store_nbr string, family string, sales string, onpromotion string")
    land(bad, "train", f"{selected_day()}-invalid-{DELIVERY_ID}")


def land_oil_correction():
    day = selected_day()
    current = spark.table("silver_oil").filter((F.col("date") == day) & ~F.col("is_imputed"))
    if current.isEmpty():
        raise ValueError("Choose a date with an observed oil price")
    fixed = current.selectExpr("CAST(date AS STRING) AS date", "CAST(oil_price + 1 AS STRING) AS dcoilwtico")
    land(fixed, "oil", f"{day}-correction-{DELIVERY_ID}")


def land_late():
    day = selected_day()
    fixed = (read_raw("train").filter((F.col("date") == day) & F.col("store_nbr").isin("1", "2", "3", "4", "5"))
             .withColumn("sales", (F.col("sales").cast("double") * 1.10).cast("string")))
    land(fixed, "train", f"{day}-late-{DELIVERY_ID}")


# New synthetic deliveries are restricted to isolated development targets.
if MODE in {"duplicate", "invalid", "oil_correction", "late"} and not SCHEMA.startswith("dev_"):
    raise ValueError("Use a development schema for synthetic test deliveries")

if MODE == "initial":
    land_initial()
elif MODE == "next":
    land_next()
elif MODE == "correction":
    land_correction()
elif MODE == "all":
    land_initial()
    while land_next():
        pass
elif MODE == "duplicate":
    land_duplicate()
elif MODE == "invalid":
    land_invalid()
elif MODE == "oil_correction":
    land_oil_correction()
elif MODE == "late":
    land_late()