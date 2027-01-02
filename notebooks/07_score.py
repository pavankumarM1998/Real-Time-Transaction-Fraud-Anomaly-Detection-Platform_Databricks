# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # 7. Score: how likely is fraud?
# MAGIC Every new payment gets a score in three steps:
# MAGIC 1. **Velocity:** what has this customer done in the last few minutes?
# MAGIC 2. **Seven fraud rules:** each rule that matches adds points.
# MAGIC 3. **The model:** gives a fraud probability.
# MAGIC
# MAGIC `fraud score = 70% model + 30% rules`. If the model cannot be loaded, the rules decide alone, so payments are never left without a score.
# MAGIC
# MAGIC **Safe to run again:** a payment is scored once. A new model is used for new payments and does not change old decisions.

# COMMAND ----------

import mlflow
from pyspark.sql import Window
from pyspark.sql.functions import col, concat_ws, count, count_if, current_timestamp, expr, lit, sum, when

catalog = "fraud_detection"
spark.sql(f"USE CATALOG {catalog}")

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE TABLE IF NOT EXISTS silver.transaction_scores (
# MAGIC   transaction_id STRING,
# MAGIC   amount_vs_customer_avg DOUBLE COMMENT 'How many times the usual amount of the customer',
# MAGIC   payments_5m BIGINT COMMENT 'Payments by the customer in 5 minutes, this one included',
# MAGIC   payments_10m BIGINT,
# MAGIC   payments_30m BIGINT,
# MAGIC   total_amount_10m DOUBLE,
# MAGIC   failed_payments_10m BIGINT COMMENT 'FAILED or DECLINED payments in 10 minutes',
# MAGIC   rule_score INT COMMENT 'Points from the seven rules, 0 to 100',
# MAGIC   rule_reasons STRING COMMENT 'The rules that matched',
# MAGIC   fraud_probability DOUBLE COMMENT 'From the model, 0 to 1. Empty if the model was not available.',
# MAGIC   fraud_score DOUBLE COMMENT '0 to 100',
# MAGIC   risk_level STRING,
# MAGIC   is_suspected_fraud BOOLEAN,
# MAGIC   scored_by STRING,
# MAGIC   model_version INT,
# MAGIC   scored_at TIMESTAMP
# MAGIC ) COMMENT 'One fraud score per payment. A score never changes once it is given.'

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: find the payments without a score
# MAGIC To count earlier payments we also need the other payments of the same customers.

# COMMAND ----------

payments = spark.read.table("silver.transactions")
scored_before = spark.read.table("silver.transaction_scores").select("transaction_id")

new_payments = payments.join(scored_before, "transaction_id", "left_anti")
new_ids = new_payments.select("transaction_id")
customers_to_check = new_payments.select("customer_id").distinct()

customer_payments = payments.join(customers_to_check, "customer_id")

print("Payments to score:", new_ids.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: velocity
# MAGIC For each payment we look back 5, 10 and 30 minutes at the same customer. The window is given in seconds: `-300` is 5 minutes ago and `0` is the payment itself.

# COMMAND ----------

by_time = Window.partitionBy("customer_id").orderBy("event_seconds")
last_5_minutes = by_time.rangeBetween(-300, 0)
last_10_minutes = by_time.rangeBetween(-600, 0)
last_30_minutes = by_time.rangeBetween(-1800, 0)

velocity = (
    customer_payments
    .withColumn("event_seconds", col("transaction_timestamp").cast("long"))
    .withColumn("payments_5m", count("*").over(last_5_minutes))
    .withColumn("payments_10m", count("*").over(last_10_minutes))
    .withColumn("payments_30m", count("*").over(last_30_minutes))
    .withColumn("total_amount_10m", sum(col("amount").cast("double")).over(last_10_minutes))
    .withColumn("failed_payments_10m",
                count_if(col("transaction_status").isin("FAILED", "DECLINED")).over(last_10_minutes))
)

# From here on we need only the new payments
velocity = velocity.join(new_ids, "transaction_id", "left_semi")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: add what we know about the customer and the merchant
# MAGIC If the customer's usual amount is missing, we count the payment as a usual one.

# COMMAND ----------

customers = spark.read.table("silver.customers").select("customer_id", "home_country", "avg_transaction_amount")
merchants = spark.read.table("silver.merchants").select(
    "merchant_id", "merchant_risk_level", "fraud_rate", "chargeback_rate"
)

details = velocity.join(customers, "customer_id", "left").join(merchants, "merchant_id", "left")

details = (
    details
    .withColumn("amount_vs_customer_avg",
                expr("coalesce(CAST(amount AS DOUBLE) / nullif(avg_transaction_amount, 0), 1)"))
    .withColumn("fraud_rate", expr("coalesce(fraud_rate, 0)"))
    .withColumn("chargeback_rate", expr("coalesce(chargeback_rate, 0)"))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: the seven fraud rules
# MAGIC Each rule has a reason, points and a condition. To change a rule, change its line here.

# COMMAND ----------

rules = [
    # reason, points, condition
    ("Large amount",              20, "amount >= 50000"),
    ("Far above usual amount",    25, "amount_vs_customer_avg >= 5"),
    ("Many payments in 5 min",    20, "payments_5m >= 5"),
    ("Large total in 10 min",     15, "total_amount_10m >= 100000"),
    ("Repeated failed payments",  10, "failed_payments_10m >= 3"),
    ("High-risk merchant",        10, "merchant_risk_level = 'HIGH'"),
    ("Payment from abroad",        5, "country_code != home_country"),
]

points = lit(0)
reasons = []

for reason, rule_points, condition in rules:
    points = points + when(expr(condition), rule_points).otherwise(0)
    reasons.append(when(expr(condition), reason))

with_rules = (
    details
    .withColumn("rule_points", points)
    .withColumn("rule_score", expr("least(rule_points, 100)"))
    .withColumn("rule_reasons", concat_ws(", ", *reasons))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: load the active model
# MAGIC `control.model_status` says which version to use. If anything goes wrong, we print why and continue with the rules only.

# COMMAND ----------

model = None
model_version = None
decision_threshold = None

try:
    active = spark.sql("SELECT model_version, decision_threshold FROM control.model_status WHERE is_active").first()
    if active is None:
        raise Exception("There is no active model")

    mlflow.set_registry_uri("databricks-uc")
    model = mlflow.sklearn.load_model(f"models:/{catalog}.ml.fraud_detection_model/{active.model_version}")
    model_version = active.model_version
    decision_threshold = active.decision_threshold
    print("Using model version", model_version)

except Exception as error:
    print("Model not available, using the rules only. Reason:", error)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: ask the model
# MAGIC These are the same six numbers, in the same order, as in `03_train_model`. The model was trained on **other** payments in the last minutes, so we take away 1 for the payment itself.

# COMMAND ----------

features = ["amount", "amount_vs_customer_avg", "velocity_5m", "velocity_30m", "fraud_rate", "chargeback_rate"]

model_input = with_rules.selectExpr(
    "transaction_id",
    "CAST(amount AS DOUBLE) AS amount",
    "amount_vs_customer_avg",
    "CAST(payments_5m - 1 AS DOUBLE) AS velocity_5m",
    "CAST(payments_30m - 1 AS DOUBLE) AS velocity_30m",
    "fraud_rate",
    "chargeback_rate",
).toPandas()

probabilities = []

if model is not None and len(model_input) > 0:
    answers = model.predict_proba(model_input[features])[:, 1]
    for transaction_id, answer in zip(model_input["transaction_id"], answers):
        probabilities.append([transaction_id, float(answer)])

probabilities = spark.createDataFrame(probabilities, "transaction_id STRING, fraud_probability DOUBLE")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: the final score
# MAGIC | Score | Risk level |
# MAGIC |---|---|
# MAGIC | 80 and more | CRITICAL |
# MAGIC | 60 to 80 | HIGH |
# MAGIC | 30 to 60 | MEDIUM |
# MAGIC | below 30 | LOW |
# MAGIC
# MAGIC A payment is **suspected fraud** if the model's probability reaches the threshold, or if the rules alone give 80 points or more.

# COMMAND ----------

scores = with_rules.join(probabilities, "transaction_id", "left")

scores = (
    scores
    .withColumn("fraud_score", expr("""
        CASE WHEN fraud_probability IS NULL THEN CAST(rule_score AS DOUBLE)
             ELSE ROUND(fraud_probability * 100 * 0.70 + rule_score * 0.30, 2) END
    """))
    .withColumn("risk_level", expr("""
        CASE WHEN fraud_score >= 80 THEN 'CRITICAL'
             WHEN fraud_score >= 60 THEN 'HIGH'
             WHEN fraud_score >= 30 THEN 'MEDIUM'
             ELSE 'LOW' END
    """))
    .withColumn("decision_threshold", lit(decision_threshold).cast("double"))
    .withColumn("is_suspected_fraud", expr(
        "coalesce(fraud_probability >= decision_threshold, false) OR rule_score >= 80"
    ))
    .withColumn("scored_by", lit("rules only" if model is None else "model and rules"))
    .withColumn("model_version", lit(model_version).cast("int"))
    .withColumn("scored_at", current_timestamp())
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 8: save the new scores
# MAGIC `MERGE` adds a payment only if it has no score yet.

# COMMAND ----------

scores.select(spark.read.table("silver.transaction_scores").columns).createOrReplaceTempView("new_scores")

spark.sql("""
    MERGE INTO silver.transaction_scores AS saved
    USING new_scores AS new
    ON saved.transaction_id = new.transaction_id
    WHEN NOT MATCHED THEN INSERT *
""")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT risk_level, is_suspected_fraud, scored_by, COUNT(*) AS payments
# MAGIC FROM silver.transaction_scores
# MAGIC GROUP BY ALL
# MAGIC ORDER BY payments DESC
