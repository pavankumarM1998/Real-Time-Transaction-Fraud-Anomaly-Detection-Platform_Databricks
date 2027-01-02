# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # 11. Monitoring: is everything running well?
# MAGIC Run it at any time. It only reads data.

# COMMAND ----------

# MAGIC %sql
# MAGIC USE CATALOG fraud_detection

# COMMAND ----------

# MAGIC %md
# MAGIC ## The last 10 runs
# MAGIC `failed_checks` should always be 0.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT checked_at, COUNT(*) AS checks, COUNT_IF(status = 'FAIL') AS failed_checks
# MAGIC FROM control.reconciliation_results
# MAGIC GROUP BY checked_at
# MAGIC ORDER BY checked_at DESC
# MAGIC LIMIT 10

# COMMAND ----------

# MAGIC %md
# MAGIC ## Files received, and why files were rejected

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT status, reason, COUNT(*) AS files, SUM(payment_rows) AS payments, MAX(checked_at) AS last_time
# MAGIC FROM control.file_log
# MAGIC GROUP BY status, reason
# MAGIC ORDER BY files DESC

# COMMAND ----------

# MAGIC %md
# MAGIC ## Bad payments

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT error_code, COUNT(*) AS payments, MAX(loaded_at) AS last_time
# MAGIC FROM silver.transactions_quarantine
# MAGIC GROUP BY error_code
# MAGIC ORDER BY payments DESC

# COMMAND ----------

# MAGIC %md
# MAGIC ## How long does a decision take?
# MAGIC Seconds from the moment a live file arrives until its payments have a score.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   f.file_name,
# MAGIC   f.arrived_at,
# MAGIC   COUNT(*) AS payments,
# MAGIC   MAX(TIMESTAMPDIFF(SECOND, f.arrived_at, g.scored_at)) AS seconds_to_score
# MAGIC FROM control.file_log f
# MAGIC JOIN gold.fraud_transaction_decisions g ON g.source_file = f.file_name
# MAGIC WHERE f.status = 'ACCEPTED' AND g.payment_source = 'live'
# MAGIC GROUP BY f.file_name, f.arrived_at
# MAGIC ORDER BY f.arrived_at DESC
# MAGIC LIMIT 10

# COMMAND ----------

# MAGIC %md
# MAGIC ## Was the model always available?
# MAGIC Payments scored by `rules only` mean that the model could not be used at that time.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT scored_by, model_version, COUNT(*) AS payments, MAX(scored_at) AS last_time
# MAGIC FROM gold.fraud_transaction_decisions
# MAGIC GROUP BY scored_by, model_version

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM control.model_status ORDER BY model_version DESC
