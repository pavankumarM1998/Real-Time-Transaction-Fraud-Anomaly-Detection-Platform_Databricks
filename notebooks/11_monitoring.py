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
# MAGIC ## Which checks failed?
# MAGIC An empty result is good. The name of the check tells you which step to open.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT checked_at, check_name, expected, actual
# MAGIC FROM control.reconciliation_results
# MAGIC WHERE status = 'FAIL'
# MAGIC ORDER BY checked_at DESC
# MAGIC LIMIT 20

# COMMAND ----------

# MAGIC %md
# MAGIC ## Files that are still waiting
# MAGIC Normally this is empty. If a file stays here for more than a few minutes, the live job has stopped or its trigger is switched off.

# COMMAND ----------

# MAGIC %sql
# MAGIC LIST '/Volumes/fraud_detection/bronze/incoming'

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
# MAGIC ## The instant check: how fast, and was it right?
# MAGIC Compares the instant answers with the decisions of the live job. They should nearly always be the same. They can differ if an earlier payment of the same customer arrived late, or if the model endpoint was switched off.
# MAGIC
# MAGIC `recorded_decision` is empty for payments that the live job has not seen yet.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   i.decision AS instant_decision,
# MAGIC   g.decision AS recorded_decision,
# MAGIC   i.scored_by,
# MAGIC   COUNT(*) AS payments,
# MAGIC   ROUND(MEDIAN(i.answer_seconds), 1) AS usual_seconds,
# MAGIC   ROUND(MAX(i.answer_seconds), 1) AS slowest_seconds
# MAGIC FROM control.instant_decisions i
# MAGIC LEFT JOIN gold.fraud_transaction_decisions g ON g.transaction_id = i.transaction_id
# MAGIC GROUP BY ALL
# MAGIC ORDER BY payments DESC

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

# MAGIC %md
# MAGIC ## Which model is active?
# MAGIC Exactly one version should have `is_active` = true.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM control.model_status ORDER BY model_version DESC

# COMMAND ----------

# MAGIC %md
# MAGIC ## Steps of the jobs that failed
# MAGIC Databricks fills this table itself, sometimes with a delay of some hours. For a run from just now, open **Jobs & Pipelines** instead. If you have no access to the system tables, this cell shows an error, and the cells above still work.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT j.job_name, t.task_key AS step, t.result_state, t.termination_code, t.period_end_time AS ended_at
# MAGIC FROM system.lakeflow.job_task_run_timeline t
# MAGIC JOIN (SELECT job_id, MAX(name) AS job_name FROM system.lakeflow.jobs GROUP BY job_id) j ON j.job_id = t.job_id
# MAGIC WHERE j.job_name IN ('fraud_setup_job', 'fraud_live_job') AND t.result_state != 'SUCCEEDED'
# MAGIC ORDER BY t.period_end_time DESC
# MAGIC LIMIT 20
