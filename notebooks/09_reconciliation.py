# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # 9. Reconciliation: does everything add up?
# MAGIC Reconciliation means comparing the data before and after each step, to prove that no payment was lost, counted twice or changed on the way:
# MAGIC
# MAGIC **files → bronze → silver → scores → gold → chat**
# MAGIC
# MAGIC Every result is saved in `control.reconciliation_results`. If a check fails, the last cell stops with an error, so the job is marked as failed.

# COMMAND ----------

from pyspark.sql.functions import current_timestamp

catalog = "fraud_detection"
spark.sql(f"USE CATALOG {catalog}")

results = {}


def compare(check, expected, actual):
    """Compare two numbers and remember the result."""
    status = "PASS" if expected == actual else "FAIL"
    results[check] = [check, float(expected), float(actual), status]
    print(status, "-", check, "- expected", expected, "- actual", actual)


def number(query):
    """Run a query that returns one number."""
    return spark.sql(query).first()[0] or 0

# COMMAND ----------

# MAGIC %md
# MAGIC ## Check 1: files → bronze
# MAGIC We read the accepted files again and compare them with the bronze table, file by file.

# COMMAND ----------

accepted_folder = f"/Volumes/{catalog}/bronze/files/accepted"

accepted_rows = (
    spark.read
    .option("header", "true")
    .schema("transaction_id STRING, customer_id STRING, merchant_id STRING, transaction_timestamp STRING, amount STRING")
    .option("enforceSchema", "true")
    .csv(accepted_folder)
    .selectExpr("transaction_id", "amount", "_metadata.file_name AS source_file")
)
accepted_rows.createOrReplaceTempView("accepted_rows")

compare(
    "Payments: accepted files and bronze",
    expected=number("SELECT COUNT(*) FROM accepted_rows"),
    actual=number("SELECT COUNT(*) FROM bronze.transactions"),
)

compare(
    "Files with a different number of payments in bronze",
    expected=0,
    actual=number("""
        SELECT COUNT(*)
        FROM (SELECT source_file, COUNT(*) AS payments FROM accepted_rows GROUP BY source_file) f
        FULL OUTER JOIN (SELECT source_file, COUNT(*) AS payments FROM bronze.transactions GROUP BY source_file) b
          ON b.source_file = f.source_file
        WHERE NOT (f.payments <=> b.payments)
    """),
)

compare(
    "Accepted files: file log and bronze",
    expected=number("SELECT COUNT(DISTINCT file_name) FROM control.file_log WHERE status = 'ACCEPTED'"),
    actual=number("SELECT COUNT(DISTINCT source_file) FROM bronze.transactions"),
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Check 2: bronze → silver
# MAGIC Every bronze row must be either a good payment or a quarantined one.

# COMMAND ----------

compare(
    "Bronze rows = good + quarantined rows",
    expected=number("SELECT COUNT(*) FROM bronze.transactions"),
    actual=number("SELECT COUNT(*) FROM silver.transactions")
    + number("SELECT COUNT(*) FROM silver.transactions_quarantine"),
)

compare(
    "Payments that are in silver twice",
    expected=0,
    actual=number("SELECT COUNT(*) - COUNT(DISTINCT transaction_id) FROM silver.transactions"),
)

compare(
    "Quarantined payments without a reason",
    expected=0,
    actual=number("SELECT COUNT(*) FROM silver.transactions_quarantine WHERE error_code IS NULL"),
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Check 3: silver → scores
# MAGIC Every payment must have exactly one score. We also work out the score again from its parts.

# COMMAND ----------

compare(
    "Payments without a score",
    expected=0,
    actual=number("""
        SELECT COUNT(*) FROM silver.transactions t
        LEFT ANTI JOIN silver.transaction_scores s ON s.transaction_id = t.transaction_id
    """),
)

compare(
    "Payments scored twice",
    expected=0,
    actual=number("SELECT COUNT(*) - COUNT(DISTINCT transaction_id) FROM silver.transaction_scores"),
)

compare(
    "Scores that do not match their parts",
    expected=0,
    actual=number("""
        SELECT COUNT(*) FROM silver.transaction_scores
        WHERE ABS(fraud_score -
            CASE WHEN fraud_probability IS NULL THEN rule_score
                 ELSE fraud_probability * 70 + rule_score * 0.30 END) > 0.01
    """),
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Check 4: silver → gold
# MAGIC Equal totals can hide a problem, such as one payment lost and another counted twice. So we also compare payment by payment.

# COMMAND ----------

compare(
    "Payments: silver and gold",
    expected=number("SELECT COUNT(*) FROM silver.transactions"),
    actual=number("SELECT COUNT(*) FROM gold.fraud_transaction_decisions"),
)

compare(
    "Total amount: silver and gold",
    expected=number("SELECT SUM(amount) FROM silver.transactions"),
    actual=number("SELECT SUM(amount) FROM gold.fraud_transaction_decisions"),
)

compare(
    "Payments with a different amount, or missing on one side",
    expected=0,
    actual=number("""
        SELECT COUNT(*)
        FROM silver.transactions s
        FULL OUTER JOIN gold.fraud_transaction_decisions g ON g.transaction_id = s.transaction_id
        WHERE NOT (s.amount <=> g.amount) OR s.transaction_id IS NULL OR g.transaction_id IS NULL
    """),
)

compare(
    "Payments with a wrong decision for their score",
    expected=0,
    actual=number("""
        SELECT COUNT(*)
        FROM gold.fraud_transaction_decisions g
        JOIN silver.transaction_scores s ON s.transaction_id = g.transaction_id
        WHERE g.decision !=
            CASE WHEN s.fraud_score >= 60 THEN 'BLOCK'
                 WHEN s.fraud_score >= 30 OR s.is_suspected_fraud THEN 'REVIEW'
                 ELSE 'ALLOW' END
    """),
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Check 5: first step → last step
# MAGIC This goes straight from the files to gold. Every payment ID in the files must be in gold with the same amount, or be in quarantine.

# COMMAND ----------

compare(
    "Payments in the files that are not in gold or quarantine",
    expected=0,
    actual=number("""
        SELECT COUNT(*) FROM accepted_rows f
        LEFT ANTI JOIN gold.fraud_transaction_decisions g
          ON g.transaction_id = TRIM(f.transaction_id) AND g.amount = TRY_CAST(f.amount AS DECIMAL(12, 2))
        LEFT ANTI JOIN silver.transactions_quarantine q
          ON q.source_file = f.source_file AND q.transaction_id <=> NULLIF(TRIM(f.transaction_id), '')
    """),
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Check 6: gold → summaries and chat

# COMMAND ----------

payments_in_gold = number("SELECT COUNT(*) FROM gold.fraud_transaction_decisions")
amount_in_gold = number("SELECT SUM(amount) FROM gold.fraud_transaction_decisions")

compare("Payments: customer summary and gold", payments_in_gold, number("SELECT SUM(payments) FROM gold.customer_fraud_summary"))
compare("Amount: customer summary and gold", amount_in_gold, number("SELECT SUM(total_amount) FROM gold.customer_fraud_summary"))
compare("Payments: merchant summary and gold", payments_in_gold, number("SELECT SUM(payments) FROM gold.merchant_fraud_summary"))
compare("Amount: merchant summary and gold", amount_in_gold, number("SELECT SUM(total_amount) FROM gold.merchant_fraud_summary"))
compare("Payments: chat and gold", payments_in_gold, number("SELECT COUNT(*) FROM gold.payments_chat"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Check 7: reference data and model
# MAGIC Every customer and merchant must be either good or in quarantine. More than one active model would be a mistake. With no active model the rules decide alone, which is allowed.

# COMMAND ----------

compare(
    "Customers: bronze and silver",
    expected=number("SELECT COUNT(DISTINCT NULLIF(TRIM(customer_id), '')) FROM bronze.customers"),
    actual=number("SELECT COUNT(customer_id) FROM silver.customers")
    + number("SELECT COUNT(customer_id) FROM silver.customers_quarantine"),
)

compare(
    "Merchants: bronze and silver",
    expected=number("SELECT COUNT(DISTINCT NULLIF(TRIM(merchant_id), '')) FROM bronze.merchants"),
    actual=number("SELECT COUNT(merchant_id) FROM silver.merchants")
    + number("SELECT COUNT(merchant_id) FROM silver.merchants_quarantine"),
)

compare(
    "More than one active model",
    expected=0,
    actual=max(number("SELECT COUNT(*) FROM control.model_status WHERE is_active") - 1, 0),
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Save and show the results
# MAGIC Each run adds its results to the table, so you can look back at earlier runs.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE TABLE IF NOT EXISTS control.reconciliation_results (
# MAGIC   check_name STRING,
# MAGIC   expected DOUBLE,
# MAGIC   actual DOUBLE,
# MAGIC   status STRING,
# MAGIC   checked_at TIMESTAMP
# MAGIC ) COMMENT 'Results of every reconciliation run'

# COMMAND ----------

results_df = spark.createDataFrame(
    list(results.values()),
    "check_name STRING, expected DOUBLE, actual DOUBLE, status STRING",
)
results_df = results_df.withColumn("checked_at", current_timestamp())
results_df.write.mode("append").saveAsTable("control.reconciliation_results")

display(results_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Stop if anything failed

# COMMAND ----------

failed = [name for name, row in results.items() if row[3] == "FAIL"]

if failed:
    raise Exception(f"{len(failed)} checks failed: {failed}")

print("All", len(results), "checks passed")
