# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # 2. Reference data: customers, merchants and past payments
# MAGIC These change slowly, so we load them as a batch and not as a stream.
# MAGIC
# MAGIC | File | Used for |
# MAGIC |---|---|
# MAGIC | `customers` | The usual payment amount and the home country |
# MAGIC | `merchants` | The risk level, fraud rate and chargeback rate |
# MAGIC | `fraud_labels` | 250,000 past payments marked as fraud or not. The model learns from these. |
# MAGIC
# MAGIC **Safe to run again:** the tables are replaced.

# COMMAND ----------

from pyspark.sql import Window
from pyspark.sql.functions import col, row_number, trim, upper

catalog = "fraud_detection"
spark.sql(f"USE CATALOG {catalog}")

reference_folder = f"/Volumes/{catalog}/bronze/files/reference"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Bronze: save the files as they are
# MAGIC Every column stays as text. Nothing is changed yet.

# COMMAND ----------

for table in ["customers", "merchants", "fraud_labels"]:
    df = (
        spark.read
        .option("header", "true")
        .csv(f"{reference_folder}/{table}_*.csv.gz")
    )
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"bronze.{table}")
    print("Loaded", table, "-", spark.read.table(f"bronze.{table}").count(), "rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Silver: clean customers and merchants
# MAGIC We give each column its correct type. If an ID appears more than once, the newest row wins.

# COMMAND ----------

def newest_row(df, id_column):
    """Keep one row per ID: the one that was updated last."""
    newest_first = Window.partitionBy(id_column).orderBy(col("updated_at").desc())
    df = df.withColumn("row_number", row_number().over(newest_first))
    return df.filter("row_number = 1").drop("row_number")

# COMMAND ----------

customers = spark.read.table("bronze.customers").select(
    trim("customer_id").alias("customer_id"),
    "customer_name",
    upper("customer_status").alias("customer_status"),
    upper("home_country").alias("home_country"),
    "home_state",
    "home_city",
    upper("customer_risk_level").alias("customer_risk_level"),
    col("avg_transaction_amount").cast("double").alias("avg_transaction_amount"),
    col("updated_at").cast("timestamp").alias("updated_at"),
)

customers = newest_row(customers, "customer_id")
customers.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("silver.customers")

# COMMAND ----------

merchants = spark.read.table("bronze.merchants").select(
    trim("merchant_id").alias("merchant_id"),
    "merchant_name",
    upper("merchant_category").alias("merchant_category"),
    "merchant_state",
    "merchant_city",
    upper("merchant_risk_level").alias("merchant_risk_level"),
    col("fraud_rate").cast("double").alias("fraud_rate"),
    col("chargeback_rate").cast("double").alias("chargeback_rate"),
    col("updated_at").cast("timestamp").alias("updated_at"),
)

merchants = newest_row(merchants, "merchant_id")
merchants.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("silver.merchants")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Silver: clean past payments
# MAGIC `velocity_5m` and `velocity_30m` tell us how many **other** payments the customer made in the 5 and 30 minutes before. Fraud often comes in bursts, so these two matter a lot.

# COMMAND ----------

fraud_labels = spark.read.table("bronze.fraud_labels").select(
    "transaction_id",
    "customer_id",
    "merchant_id",
    col("transaction_timestamp").cast("timestamp").alias("transaction_timestamp"),
    col("amount").cast("double").alias("amount"),
    col("velocity_5m").cast("double").alias("velocity_5m"),
    col("velocity_30m").cast("double").alias("velocity_30m"),
    col("amount_vs_customer_avg").cast("double").alias("amount_vs_customer_avg"),
    col("is_fraud").cast("int").alias("is_fraud"),
)

fraud_labels.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("silver.fraud_labels")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC   is_fraud,
# MAGIC   COUNT(*) AS payments,
# MAGIC   ROUND(AVG(amount)) AS average_amount,
# MAGIC   ROUND(AVG(amount_vs_customer_avg), 1) AS times_usual_amount,
# MAGIC   ROUND(AVG(velocity_5m), 1) AS other_payments_in_5_minutes
# MAGIC FROM silver.fraud_labels
# MAGIC GROUP BY is_fraud
