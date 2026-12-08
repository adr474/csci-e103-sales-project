# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 06 - Data quality scorecard
# MAGIC Checks of the existing Bronze, Silver and Gold tables. Shared configuration initializes operational tables if missing; the checks do not modify business data. Unknown stores are warnings, matching the original pipeline policy.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

base = f"{CATALOG}.{SCHEMA}"
print(f"Validating {base}")

def table(name):
    return spark.table(f"{base}.{name}")


checks = []


def record(layer, name, errors, warning=False):
    checks.append((layer, name, int(errors), "PASS" if errors == 0 else "WARN" if warning else "FAIL"))


def unique(layer, name, keys):
    record(layer, f"{name}: unique keys", table(name).groupBy(*keys).count().filter("count > 1").count())

# COMMAND ----------

for source in ["train", "test", "stores", "oil", "holidays_events", "transactions"]:
    name = f"bronze_{source}"
    exists = spark.catalog.tableExists(f"{base}.{name}")
    record("Bronze", f"{source}: populated", int(not exists or table(name).isEmpty()))
    if exists:
        required = {"_source_file", "_file_mod_ts", "_batch", "_ingest_ts", "_rescued_data"}
        record("Bronze", f"{source}: lineage schema", len(required - set(table(name).columns)))
        if "_rescued_data" in table(name).columns:
            record("Bronze", f"{source}: rescued rows", table(name).filter("_rescued_data IS NOT NULL").count(), True)

required_tables = ["silver_sales", "silver_transactions", "silver_stores", "silver_oil", "silver_holidays", "silver_holiday_store_day", "silver_test", "gold_store_daily", "gold_family_daily", "gold_store_monthly", "gold_family_oil_corr", "gold_holiday_lift", "gold_sales_enriched_v"]
missing = [name for name in required_tables if not spark.catalog.tableExists(f"{base}.{name}")]
assert not missing, f"Run 02–04 first; missing objects: {missing}"

sales = table("silver_sales")
txn = table("silver_transactions")
stores = table("silver_stores")
unique("Silver", "silver_sales", ["date", "store_nbr", "family"])
unique("Silver", "silver_transactions", ["date", "store_nbr"])
unique("Silver", "silver_stores", ["store_nbr"])
unique("Silver", "silver_oil", ["date"])
unique("Silver", "silver_holiday_store_day", ["date", "store_nbr"])
record("Silver", "Invalid sales keys", sales.filter("date IS NULL OR store_nbr IS NULL OR store_nbr <= 0 OR family IS NULL OR trim(family) = ''").count())
record("Silver", "Invalid sales / promotions", sales.filter(F.col("sales").isNull() | F.isnan("sales") | (F.col("sales") < 0) | (F.col("sales") == float("inf")) | F.col("onpromotion").isNull() | (F.col("onpromotion") < 0)).count())
record("Silver", "Invalid transactions", txn.filter("date IS NULL OR store_nbr IS NULL OR store_nbr <= 0 OR transactions IS NULL OR transactions < 0").count())
record("Silver", "Unknown sales store IDs", sales.join(stores.select("store_nbr"), "store_nbr", "left_anti").count(), True)
record("Silver", "Unknown transaction store IDs", txn.join(stores.select("store_nbr"), "store_nbr", "left_anti").count(), True)

# COMMAND ----------

store_keys = ["date", "store_nbr"]
family_keys = ["date", "family", "region_group"]
month_keys = ["month", "store_nbr"]
for name, keys in [("gold_store_daily", store_keys), ("gold_family_daily", family_keys), ("gold_store_monthly", month_keys)]:
    unique("Gold", name, keys)


def reconcile(name, expected, actual, keys, metric):
    # Null-safe key match, detect missing keys, and tolerate one cent of rounding.
    e = expected.select(*keys, F.round(F.col(metric), 2).alias("value")).alias("e")
    a = actual.select(*keys, F.round(F.col(metric), 2).alias("value")).alias("a")
    from functools import reduce
    condition = reduce(lambda x, y: x & y, [F.col(f"e.{k}").eqNullSafe(F.col(f"a.{k}")) for k in keys])
    errors = e.join(a, condition, "full").filter(F.col("e.value").isNull() | F.col("a.value").isNull() | (F.abs(F.col("e.value") - F.col("a.value")) > 0.010001)).count()
    record("Gold", name, errors)


store_expected = sales.groupBy(*store_keys).agg(F.sum("sales").alias("total_sales"))
family_expected = sales.groupBy(*family_keys).agg(F.sum("sales").alias("total_sales"))
daily = table("gold_store_daily")
monthly_expected = daily.withColumn("month", F.trunc("date", "MM")).groupBy(*month_keys).agg(F.sum("total_sales").alias("monthly_sales"))
reconcile("Sales by date and store", store_expected, daily, store_keys, "total_sales")
reconcile("Sales by date, family and region", family_expected, table("gold_family_daily"), family_keys, "total_sales")
reconcile("Sales by month and store", monthly_expected, table("gold_store_monthly"), month_keys, "monthly_sales")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Downstream table contracts
# MAGIC These are the input columns required by 00a_silver_views and the existing enriched view.

# COMMAND ----------

contracts = {
    "silver_sales": {"date": "date", "store_nbr": "int", "family": "string", "sales": "double", "onpromotion": "int"},
    "silver_stores": {"store_nbr": "int", "city": "string", "state": "string", "store_type": "string", "cluster": "int"},
    "silver_oil": {"date": "date", "oil_price": "double", "is_imputed": "boolean"},
    "silver_holidays": {"date": "date", "holiday_type": "string", "locale": "string", "locale_name": "string", "description": "string", "transferred": "boolean"},
    "silver_transactions": {"date": "date", "store_nbr": "int", "transactions": "int"},
    "silver_test": {"id": "bigint", "date": "date", "store_nbr": "int", "family": "string", "onpromotion": "int"},
    "gold_sales_enriched_v": {"date": "date", "store_nbr": "int", "family": "string", "sales": "double", "onpromotion": "int", "transactions": "int", "oil_price": "double", "is_holiday": "boolean"}
}
for name, expected_types in contracts.items():
    actual_types = dict(table(name).dtypes)
    mismatches = [c for c, dtype in expected_types.items() if actual_types.get(c) != dtype]
    if mismatches:
        print(f"{name} contract mismatches: {mismatches}")
    record("Handoff", f"{name}: downstream column types", len(mismatches))
record("Handoff", "Enriched view preserves sales grain", int(table("gold_sales_enriched_v").count() != sales.count()))

# COMMAND ----------

result = spark.createDataFrame(checks, "layer string, check string, errors long, status string")
display(result)
print(f"Passed: {sum(r[3] == 'PASS' for r in checks)} | Warnings: {sum(r[3] == 'WARN' for r in checks)} | Failed: {sum(r[3] == 'FAIL' for r in checks)}")
assert not any(r[3] == "FAIL" for r in checks), "Critical data quality checks failed"

# COMMAND ----------

# MAGIC %md
# MAGIC The differences might be due to rounding across thousands of groups.

# COMMAND ----------

for name, col in [
    ("silver_sales", "sales"),
    ("gold_store_daily", "total_sales"),
    ("gold_family_daily", "total_sales")
]:
    df = table(name)
    print(name, df.count(), df.agg(F.sum(col)).first()[0])