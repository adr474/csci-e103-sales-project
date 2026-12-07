# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 05 - BI Analyst: Security Setup
# MAGIC **CSCI E-103 Final Project, Group 2 - BI Analyst track**
# MAGIC
# MAGIC The following only runs once after `04_bi_daily_reporting`.
# MAGIC
# MAGIC | Groups | Users | Visibility |
# MAGIC |---|---|---|
# MAGIC | `group2_bi_analysts` | Data Engineers, Data Scientists, and Analysts | everything in both schemas and include the raw data |
# MAGIC | `group2_executives` | enterprise viewers | aggregates |
# MAGIC
# MAGIC Unity Catalog in which a group sees nothing until it is granted `USE CATALOG` and `USE SCHEMA` plus `SELECT` on specific objects. This is a schema level `SELECT` flow down to every current and future table, which is right for analysts to see the raw and wrong for enterprise users. Executives are granted **table by table**.
# MAGIC
# MAGIC The two schemas are the BI tables live in `bi_schema` and the EDA insight tables in `science_schema` which are both defaulting to `dev_felicia`. Executives need a grant on tables in each.

# COMMAND ----------

dbutils.widgets.text("catalog", "final_sales_project_group_2", "Catalog")
dbutils.widgets.text("science_schema", "dev_felicia", "Schema with Science gold + EDA tables")
dbutils.widgets.text("bi_schema", "dev_felicia", "Schema with BI tables")
dbutils.widgets.text("analyst_group", "group2_bi_analysts", "UC group: full access")
dbutils.widgets.text("exec_group", "group2_executives", "UC group: aggregates only")
dbutils.widgets.dropdown("fallback_mode", "demo", ["demo", "skip"], "If a group does not exist")
dbutils.widgets.text("analyst_fallback", "", "Demo analyst principal (blank = current user)")
dbutils.widgets.text("exec_fallback", "account users", "Demo executive principal (user email or 'account users')")

CATALOG = dbutils.widgets.get("catalog")
SCI = dbutils.widgets.get("science_schema")
BI = dbutils.widgets.get("bi_schema")
ANALYSTS = dbutils.widgets.get("analyst_group")
EXECS = dbutils.widgets.get("exec_group")
FALLBACK_MODE = dbutils.widgets.get("fallback_mode")
CURRENT_USER = spark.sql("SELECT current_user()").first()[0]
ANALYST_FALLBACK = dbutils.widgets.get("analyst_fallback").strip() or CURRENT_USER
EXEC_FALLBACK = dbutils.widgets.get("exec_fallback").strip()

TS = lambda name: f"{CATALOG}.{SCI}.{name}"
TB = lambda name: f"{CATALOG}.{BI}.{name}"
SCHEMAS = list(dict.fromkeys([SCI, BI]))

def run(sql):
    return spark.sql(sql)

print(f"Security setup for {CATALOG} | schemas: {SCHEMAS} | user: {CURRENT_USER}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Enterprise Executives Accessibility 
# MAGIC Aggregates only

# COMMAND ----------

# 04_bi_daily_reporting
EXEC_BI_TABLES = [
    "gold_bi_kpis", "gold_bi_forecast_vs_actual_daily", "gold_bi_accuracy_by_horizon",
    "gold_bi_accuracy_trend", "gold_bi_family_accuracy", "gold_bi_sales_trend", "gold_bi_sales_by_state",
]
# 01a in science_schema
EXEC_EDA_TABLES = [ 
    "gold_calendar_patterns", "gold_family_profile", "gold_promo_performance_index",
    "gold_holiday_effects", "gold_monthly_sales_oil", "gold_eda_findings",
]
EXEC_TABLES = [TB(t) for t in EXEC_BI_TABLES] + [TS(t) for t in EXEC_EDA_TABLES]

# Pre-check
needed = EXEC_TABLES + [TB("gold_bi_store_accuracy")]
missing = [t for t in needed if not spark.catalog.tableExists(t)]
assert not missing, f"Run 04_bi_daily_reporting (and 01a) first. Missing: {missing}"
print(f"Pre-flight OK: {len(EXEC_TABLES)} executive tables exist")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Groups
# MAGIC This checks whether the groups actually exist for grant in `USE CATALOG`.

# COMMAND ----------

def resolve_principal(group, fallback):
    """Returns (principal, kind) where kind is 'group', 'fallback' or None."""
    try:
        run(f"GRANT USE CATALOG ON CATALOG {CATALOG} TO `{group}`")
        print(f"OK     group `{group}` exists")
        return group, "group"
    except Exception as e:
        msg = str(e)
        if "PRINCIPAL_DOES_NOT_EXIST" in msg or "Could not find principal" in msg:
            if FALLBACK_MODE == "demo" and fallback:
                print(f"NOTE   group `{group}` not found -> demo stand-in `{fallback}`")
                return fallback, "fallback"
            print(f"SKIP   group `{group}` not found and no stand-in used (fallback_mode={FALLBACK_MODE}, fallback='{fallback}')")
        else:
            print(f"FAILED probing `{group}`: {msg.splitlines()[0]}")
        return None, None

ANALYST_P, ANALYST_KIND = resolve_principal(ANALYSTS, ANALYST_FALLBACK)
EXEC_P, EXEC_KIND = resolve_principal(EXECS, EXEC_FALLBACK)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. GRANTs

# COMMAND ----------

results = []
def safe(stmt):
    try:
        run(stmt); results.append(("OK", stmt))
    except Exception as e:
        results.append(("FAILED", f"{stmt} -> {str(e).splitlines()[0]}"))

# Analyst
if ANALYST_P:
    safe(f"GRANT USE CATALOG ON CATALOG {CATALOG} TO `{ANALYST_P}`")
    for sch in SCHEMAS:
        safe(f"GRANT USE SCHEMA ON SCHEMA {CATALOG}.{sch} TO `{ANALYST_P}`")
        safe(f"GRANT SELECT ON SCHEMA {CATALOG}.{sch} TO `{ANALYST_P}`")

# Executive
if EXEC_P:
    safe(f"GRANT USE CATALOG ON CATALOG {CATALOG} TO `{EXEC_P}`")
    for sch in SCHEMAS:
        safe(f"GRANT USE SCHEMA ON SCHEMA {CATALOG}.{sch} TO `{EXEC_P}`")
    for t in EXEC_TABLES:
        safe(f"GRANT SELECT ON TABLE {t} TO `{EXEC_P}`")

ok = sum(1 for s, _ in results if s == "OK")
print(f"Grants applied: {ok} OK, {len(results) - ok} failed")
for s, m in results:
    if s != "OK":
        print("FAILED", m)
print(f"Analyst role: {ANALYST_P} ({ANALYST_KIND})")
print(f"Executive role: {EXEC_P} ({EXEC_KIND})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Protection
# MAGIC Since enterprise executives are not granted `gold_bi_store_accuracy`, but are able to view a safe version of it. So the store number and city are shown only to analysts and masked for everyone else. The check is `is_account_group_member()` when the analyst role is a real group or `current_user()`.

# COMMAND ----------

if ANALYST_KIND == "group":
    ANALYST_COND = f"is_account_group_member('{ANALYST_P}')"
elif ANALYST_P:
    ANALYST_COND = f"current_user() = '{ANALYST_P}'"
else:
    ANALYST_COND = "FALSE"

run(f"""
CREATE OR REPLACE VIEW {TB('gold_bi_store_accuracy_secure')} AS
SELECT CASE WHEN {ANALYST_COND} THEN CAST(store_nbr AS STRING) ELSE 'restricted' END AS store,
       CASE WHEN {ANALYST_COND} THEN city ELSE NULL END AS city,
       state, store_type, wape, bias_pct, total_actual
FROM {TB('gold_bi_store_accuracy')}
""")
if EXEC_P:
    safe(f"GRANT SELECT ON VIEW {TB('gold_bi_store_accuracy_secure')} TO `{EXEC_P}`")
    print(results[-1])
display(spark.table(TB("gold_bi_store_accuracy_secure")).limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Test scenario 
# MAGIC This overall helps with defining roles and seeing accesibility.

# COMMAND ----------

print("Current user:", CURRENT_USER)
print("In analyst group?", spark.sql(f"SELECT is_account_group_member('{ANALYSTS}')").first()[0])
print("In exec group?   ", spark.sql(f"SELECT is_account_group_member('{EXECS}')").first()[0])
for sch in SCHEMAS:
    display(run(f"SHOW GRANTS ON SCHEMA {CATALOG}.{sch}"))
display(run(f"SHOW GRANTS ON TABLE {TB('gold_bi_kpis')}"))
display(run(f"SHOW GRANTS ON TABLE {TB('gold_bi_store_accuracy')}"))