# Databricks notebook source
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

display(dbutils.fs.ls(BASE))
display(dbutils.fs.ls(KAGGLE_DIR))

# COMMAND ----------

import re

dbutils.widgets.dropdown("mode", "initial", ["initial", "next", "correction", "all"])
dbutils.widgets.text("history_end", "2017-07-31")
MODE = dbutils.widgets.get("mode")
HISTORY_END = dbutils.widgets.get("history_end")
LAST_DAY = "2017-08-15"   # last date in Kaggle's train.csv

def read_raw(name):
    # Keep everything as string for now we'll do type conversions in the silver layer
    return spark.read.option("header", True).csv(f"{KAGGLE_DIR}/{name}.csv")

def land(df, table, folder):
    # Write df as a single CSV file to LANDING/<table>/d_<folder>/. Overwrite mode means re-landing the same folder replaces it rather than duplicating it.
    (df.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{LANDING}/{table}/d_{folder}"))

def last_landed_day():
    # Return the most recent daily folder (YYYY-MM-DD) landed for train, or HISTORY_END if none yet.
    names = [f.name for f in dbutils.fs.ls(f"{LANDING}/train")]
    days = sorted(m.group(1) for m in (re.match(r"d_(\d{4}-\d{2}-\d{2})/?$", n) for n in names) if m)
    return days[-1] if days else HISTORY_END

def land_initial():
    # Land the first full load: reference files in full, and fact files up to and including HISTORY_END.
    land(read_raw("stores"), "stores", "initial")
    land(read_raw("test"), "test", "initial")
    land(read_raw("holidays_events"), "holidays_events", "initial")
    for t in ["train", "transactions", "oil"]:
        land(read_raw(t).filter(F.col("date") <= HISTORY_END), t, "initial")
    print(f"Landed initial history up to {HISTORY_END}")

def land_day(day):
    # Land one day's slice of the three daily-changing files (train, transactions, oil).
    for t in ["train", "transactions", "oil"]:
        land(read_raw(t).filter(F.col("date") == day), t, day)
    print(f"Landed {day}")

def land_next():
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
    land(fixed, "train", f"{day}-correction")
    print(f"Landed a +10% sales correction for stores 1-5 on {day}")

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