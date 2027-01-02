# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # 8. Gold: the decision
# MAGIC | Decision | When | What it means |
# MAGIC |---|---|---|
# MAGIC | `BLOCK` | Fraud score is 60 or more | Stop the payment |
# MAGIC | `REVIEW` | Fraud score is 30 to 60, or suspected fraud | A person should look at it |
# MAGIC | `ALLOW` | Everything else | Let it through |
# MAGIC
# MAGIC **Safe to run again:** the tables are rebuilt from silver, so the result is the same every time.

# COMMAND ----------

catalog = "fraud_detection"
spark.sql(f"USE CATALOG {catalog}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## One row per payment, with its decision

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE gold.fraud_transaction_decisions
# MAGIC COMMENT 'One row per payment, with its fraud score and the decision'
# MAGIC AS
# MAGIC SELECT
# MAGIC   t.transaction_id,
# MAGIC   t.transaction_timestamp,
# MAGIC   t.amount,
# MAGIC   t.currency_code,
# MAGIC   t.payment_method,
# MAGIC   t.transaction_status,
# MAGIC   t.country_code,
# MAGIC   t.customer_id,
# MAGIC   c.home_city,
# MAGIC   c.home_state,
# MAGIC   c.customer_risk_level,
# MAGIC   t.merchant_id,
# MAGIC   m.merchant_name,
# MAGIC   t.merchant_category,
# MAGIC   m.merchant_risk_level,
# MAGIC   CASE
# MAGIC     WHEN s.fraud_score >= 60 THEN 'BLOCK'
# MAGIC     WHEN s.fraud_score >= 30 OR s.is_suspected_fraud THEN 'REVIEW'
# MAGIC     ELSE 'ALLOW'
# MAGIC   END AS decision,
# MAGIC   s.fraud_score,
# MAGIC   s.fraud_probability,
# MAGIC   s.rule_score,
# MAGIC   s.rule_reasons,
# MAGIC   s.risk_level,
# MAGIC   s.is_suspected_fraud,
# MAGIC   s.amount_vs_customer_avg,
# MAGIC   s.payments_5m,
# MAGIC   s.payments_10m,
# MAGIC   s.total_amount_10m,
# MAGIC   s.failed_payments_10m,
# MAGIC   s.scored_by,
# MAGIC   s.model_version,
# MAGIC   t.payment_source,
# MAGIC   t.source_file,
# MAGIC   s.scored_at
# MAGIC FROM silver.transactions t
# MAGIC JOIN silver.transaction_scores s ON s.transaction_id = t.transaction_id
# MAGIC LEFT JOIN silver.customers c ON c.customer_id = t.customer_id
# MAGIC LEFT JOIN silver.merchants m ON m.merchant_id = t.merchant_id

# COMMAND ----------

# MAGIC %md
# MAGIC ## One row per customer

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE gold.customer_fraud_summary
# MAGIC COMMENT 'One row per customer with payments'
# MAGIC AS
# MAGIC SELECT
# MAGIC   customer_id,
# MAGIC   COUNT(*) AS payments,
# MAGIC   SUM(amount) AS total_amount,
# MAGIC   COUNT_IF(decision = 'BLOCK') AS blocked_payments,
# MAGIC   COUNT_IF(decision = 'REVIEW') AS review_payments,
# MAGIC   COALESCE(SUM(amount) FILTER (WHERE decision = 'BLOCK'), 0) AS blocked_amount,
# MAGIC   COUNT_IF(is_suspected_fraud) AS suspected_payments,
# MAGIC   COALESCE(SUM(amount) FILTER (WHERE is_suspected_fraud), 0) AS suspected_amount,
# MAGIC   ROUND(100 * COUNT_IF(is_suspected_fraud) / COUNT(*), 2) AS suspected_percentage,
# MAGIC   ROUND(AVG(fraud_score), 2) AS average_fraud_score,
# MAGIC   MAX(fraud_score) AS highest_fraud_score,
# MAGIC   MAX_BY(risk_level, fraud_score) AS highest_risk_level,
# MAGIC   MAX(transaction_timestamp) AS last_payment_at
# MAGIC FROM gold.fraud_transaction_decisions
# MAGIC GROUP BY customer_id

# COMMAND ----------

# MAGIC %md
# MAGIC ## One row per merchant

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE TABLE gold.merchant_fraud_summary
# MAGIC COMMENT 'One row per merchant with payments'
# MAGIC AS
# MAGIC SELECT
# MAGIC   merchant_id,
# MAGIC   merchant_name,
# MAGIC   MAX(merchant_category) AS merchant_category,
# MAGIC   merchant_risk_level,
# MAGIC   COUNT(*) AS payments,
# MAGIC   SUM(amount) AS total_amount,
# MAGIC   COUNT_IF(decision = 'BLOCK') AS blocked_payments,
# MAGIC   COUNT_IF(decision = 'REVIEW') AS review_payments,
# MAGIC   COALESCE(SUM(amount) FILTER (WHERE decision = 'BLOCK'), 0) AS blocked_amount,
# MAGIC   COUNT_IF(is_suspected_fraud) AS suspected_payments,
# MAGIC   COALESCE(SUM(amount) FILTER (WHERE is_suspected_fraud), 0) AS suspected_amount,
# MAGIC   ROUND(100 * COUNT_IF(is_suspected_fraud) / COUNT(*), 2) AS suspected_percentage,
# MAGIC   ROUND(AVG(fraud_score), 2) AS average_fraud_score,
# MAGIC   MAX(fraud_score) AS highest_fraud_score,
# MAGIC   MAX_BY(risk_level, fraud_score) AS highest_risk_level
# MAGIC FROM gold.fraud_transaction_decisions
# MAGIC GROUP BY merchant_id, merchant_name, merchant_risk_level

# COMMAND ----------

# MAGIC %md
# MAGIC ## The view for the chat
# MAGIC The chat reads only this view. It has no customer names, device numbers or internet addresses.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE VIEW gold.payments_chat
# MAGIC COMMENT 'One row per payment, for the chat. No personal details.'
# MAGIC AS
# MAGIC SELECT
# MAGIC   transaction_id,
# MAGIC   transaction_timestamp,
# MAGIC   amount,
# MAGIC   payment_method,
# MAGIC   transaction_status,
# MAGIC   country_code,
# MAGIC   customer_id,
# MAGIC   home_city,
# MAGIC   home_state,
# MAGIC   customer_risk_level,
# MAGIC   merchant_id,
# MAGIC   merchant_name,
# MAGIC   merchant_category,
# MAGIC   merchant_risk_level,
# MAGIC   decision,
# MAGIC   fraud_score,
# MAGIC   fraud_probability,
# MAGIC   rule_score,
# MAGIC   rule_reasons,
# MAGIC   risk_level,
# MAGIC   amount_vs_customer_avg,
# MAGIC   payments_5m,
# MAGIC   scored_by,
# MAGIC   payment_source
# MAGIC FROM gold.fraud_transaction_decisions

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT decision, COUNT(*) AS payments, SUM(amount) AS total_amount, MAX(fraud_score) AS highest_score
# MAGIC FROM gold.fraud_transaction_decisions
# MAGIC GROUP BY decision
# MAGIC ORDER BY payments DESC
