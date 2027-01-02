# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # How the fraud platform works, step by step
# MAGIC A bank wants to stop stolen cards. Every payment must be checked at once, and every decision must be explained: **allow, review or block**.
# MAGIC
# MAGIC Read from top to bottom and run each cell to see the real data at that step. Nothing here changes the data. All customers, shops and payments are made up.
# MAGIC
# MAGIC **Two decisions for every payment:**
# MAGIC - **Instant decision**, after about 2 seconds: the web page runs one SQL query and asks the model.
# MAGIC - **Recorded decision**, after about two minutes: web page → file → bronze → silver → score → gold → reports and chat. This one is checked fully and kept.
# MAGIC
# MAGIC To build the project yourself, follow `Fraud_Detection_Step_by_Step_Guide.pdf`.

# COMMAND ----------

# MAGIC %sql
# MAGIC USE CATALOG fraud_detection

# COMMAND ----------

# MAGIC %md
# MAGIC ## The layout
# MAGIC There are two jobs:
# MAGIC
# MAGIC | Job | When | Notebooks |
# MAGIC |---|---|---|
# MAGIC | `fraud_setup_job` | Once, and again to train a new model | `01_setup`, `02_reference_data`, `03_train_model`, `04_first_payments`, `12_instant_check` |
# MAGIC | `fraud_live_job` | By itself, when a payment file arrives | `05_bronze`, `06_silver`, `07_score`, `08_gold`, `09_reconciliation` |
# MAGIC
# MAGIC Three more notebooks are run by hand: `10_recovery_tests`, `11_monitoring` and `13_real_payments`.
# MAGIC
# MAGIC The cell below lists every table and view we made.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT table_schema, table_name, comment
# MAGIC FROM information_schema.tables
# MAGIC WHERE table_schema IN ('bronze', 'silver', 'gold', 'control')
# MAGIC ORDER BY table_schema, table_name

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1. Know the customers and the merchants
# MAGIC To see that a payment is strange, we must know what is normal. `avg_transaction_amount` is the usual payment of each customer. Every merchant has a risk level.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT customer_id, home_city, home_country, avg_transaction_amount FROM silver.customers ORDER BY customer_id LIMIT 3

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2. Learn from the past
# MAGIC `fraud_labels` holds 250,000 past payments. For each one we know if it was fraud. Compare the two rows below: fraud is larger than usual **and** comes in quick bursts.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   IF(is_fraud = 1, 'Fraud', 'Normal') AS payment_type,
# MAGIC   COUNT(*) AS payments,
# MAGIC   ROUND(AVG(amount_vs_customer_avg), 1) AS times_usual_amount,
# MAGIC   ROUND(AVG(velocity_5m), 1) AS other_payments_in_5_minutes
# MAGIC FROM silver.fraud_labels
# MAGIC GROUP BY is_fraud

# COMMAND ----------

# MAGIC %md
# MAGIC `03_train_model` teaches a model this difference. It trains on the older payments and tests on the newest ones, which the model has never seen.
# MAGIC - **Precision:** of the payments we flag, how many are really fraud?
# MAGIC - **Recall:** of the real fraud, how much do we catch?
# MAGIC
# MAGIC Only a model that passes the quality check becomes active.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT model_version, status, is_active, decision_threshold, test_precision, test_recall, trained_at
# MAGIC FROM control.model_status ORDER BY model_version DESC

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3. A payment file arrives
# MAGIC The web page saves payments as a CSV file in a **volume**, which is a folder inside Databricks. The live job sees the file and starts.
# MAGIC
# MAGIC First it checks the file. A wrong name, wrong columns or an empty file means the file is rejected.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT file_name, status, reason, payment_rows, checked_at
# MAGIC FROM control.file_log ORDER BY checked_at DESC LIMIT 5

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4. Bronze: save the payment exactly as it arrived
# MAGIC **Auto Loader** reads the accepted files as a stream. It remembers which files it has read, so it never reads one twice. Every column is still text.
# MAGIC
# MAGIC **Why keep the raw text?** If we find a mistake in a later step, we can fix the code and rebuild from here.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT transaction_id, customer_id, transaction_timestamp, amount, transaction_status, payment_source
# MAGIC FROM bronze.transactions ORDER BY loaded_at DESC LIMIT 3

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5. Silver: good payments and bad payments
# MAGIC Silver and score are streams too: they read only the payments that are new. Each payment is checked: does it have an ID, a real date, a positive amount, a known customer? Good payments go to `transactions`. Bad ones go to `transactions_quarantine` with a reason, so nothing disappears. The table below is empty until a bad payment arrives.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT error_code, transaction_id, amount_text, source_file
# MAGIC FROM silver.transactions_quarantine ORDER BY loaded_at DESC LIMIT 5

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6. Score: how likely is fraud?
# MAGIC **First the velocity:** how many payments did this customer make in the last 5, 10 and 30 minutes?
# MAGIC
# MAGIC **Then seven rules.** Each rule that matches adds points:
# MAGIC
# MAGIC | Rule | Points |
# MAGIC |---|---|
# MAGIC | Payment of ₹50,000 or more | 20 |
# MAGIC | 5 times the usual amount or more | 25 |
# MAGIC | 5 payments or more in 5 minutes | 20 |
# MAGIC | ₹100,000 or more in 10 minutes | 15 |
# MAGIC | 3 failed payments or more in 10 minutes | 10 |
# MAGIC | High-risk merchant | 10 |
# MAGIC | Payment from another country | 5 |
# MAGIC
# MAGIC **Then the model** gives a probability. The final score is 70% model and 30% rules. If the model is not available, the rules decide alone.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT transaction_id, payments_5m, ROUND(amount_vs_customer_avg, 1) AS times_usual, rule_score, rule_reasons,
# MAGIC        ROUND(fraud_probability, 3) AS fraud_probability, fraud_score
# MAGIC FROM silver.transaction_scores ORDER BY fraud_score DESC LIMIT 5

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7. Gold: the decision
# MAGIC - Score 60 or more: **BLOCK**
# MAGIC - Score 30 to 60, or suspected fraud: **REVIEW**
# MAGIC - Everything else: **ALLOW**

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT decision, COUNT(*) AS payments, SUM(amount) AS total_amount
# MAGIC FROM gold.fraud_transaction_decisions GROUP BY decision ORDER BY payments DESC

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 8. Reconciliation: prove nothing was lost
# MAGIC `09_reconciliation` compares the data before and after each step. If a payment is lost, counted twice or changed, the job fails, so a mistake is not missed. These are the results of the latest run:

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT check_name, expected, actual, status, checked_at
# MAGIC FROM control.reconciliation_results
# MAGIC WHERE checked_at = (SELECT MAX(checked_at) FROM control.reconciliation_results)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 9. The instant check
# MAGIC A shop cannot wait two minutes. So the web page also decides by itself, with the same seven rules, the same model and the same formula. The model is online at a **model serving endpoint** (`12_instant_check`).
# MAGIC
# MAGIC Every instant answer is saved. Here we compare it with the recorded decision. The table is empty until you send a payment from the web page.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT i.checked_at, i.amount, i.answer_seconds, i.decision AS instant_decision, g.decision AS recorded_decision
# MAGIC FROM control.instant_decisions i
# MAGIC LEFT JOIN gold.fraud_transaction_decisions g ON g.transaction_id = i.transaction_id
# MAGIC ORDER BY i.checked_at DESC, i.transaction_timestamp DESC LIMIT 10

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 10. Ask questions
# MAGIC Open **Genie** in the left menu, then **Ask about payments and fraud**. Type a question in plain English, such as *How many payments were blocked today?* Genie writes the SQL, runs it on `gold.payments_chat` and explains the result.
# MAGIC
# MAGIC ## Try it yourself
# MAGIC Start the web page (see `README.md`), send the test **Burst of payments**, and watch the first payments being allowed and the last ones blocked.
