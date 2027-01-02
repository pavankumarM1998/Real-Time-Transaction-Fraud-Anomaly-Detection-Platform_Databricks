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
from pyspark.sql.functions import col, expr, row_number, trim, upper, when

catalog = "fraud_detection"
spark.sql(f"USE CATALOG {catalog}")

reference_folder = f"/Volumes/{catalog}/bronze/files/reference"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Bronze: save the files as they are
# MAGIC Every column stays as text. Nothing is changed yet. If a file is missing a column we need, the notebook stops here and the old tables stay as they are.

# COMMAND ----------

needed_columns = {
    "customers": [
        "customer_id", "customer_name", "customer_status", "home_country", "home_state", "home_city",
        "customer_risk_level", "avg_monthly_spend", "avg_transaction_amount", "updated_at",
    ],
    "merchants": [
        "merchant_id", "merchant_name", "merchant_category", "merchant_state", "merchant_city",
        "merchant_risk_level", "chargeback_rate", "fraud_rate", "updated_at",
    ],
    "fraud_labels": [
        "transaction_id", "customer_id", "merchant_id", "transaction_timestamp", "amount",
        "velocity_5m", "velocity_30m", "amount_vs_customer_avg", "is_fraud",
    ],
}

for table, columns in needed_columns.items():
    df = (
        spark.read
        .option("header", "true")
        .csv(f"{reference_folder}/{table}_*.csv.gz")
    )
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise Exception(f"The {table} file has no column {missing}")

    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"bronze.{table}")
    print("Loaded", table, "-", spark.read.table(f"bronze.{table}").count(), "rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Silver: clean customers and merchants
# MAGIC We give each column its correct type. If an ID appears more than once, the newest row wins.
# MAGIC
# MAGIC If a number or a date cannot be read, the notebook stops with an error that shows the value.
# MAGIC
# MAGIC Then we check each row. Good rows go to `silver.customers` and `silver.merchants`. Bad rows go to a quarantine table with the reason.

# COMMAND ----------

def newest_row(df, id_column):
    """Keep one row per ID: the one that was updated last."""
    newest_first = Window.partitionBy(id_column).orderBy(col("updated_at").desc())
    df = df.withColumn("row_number", row_number().over(newest_first))
    return df.filter("row_number = 1").drop("row_number")


def save_good_and_bad(df, table):
    """Save the good rows in the table, and the bad rows in <table>_quarantine."""
    good = df.filter("error_code IS NULL").drop("error_code")
    bad = df.filter("error_code IS NOT NULL")

    good.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(table)
    bad.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{table}_quarantine")

    print(table, "- good:", spark.read.table(table).count(),
          "- quarantine:", spark.read.table(f"{table}_quarantine").count())

# COMMAND ----------

customers = spark.read.table("bronze.customers").select(
    expr("nullif(trim(customer_id), '')").alias("customer_id"),
    expr("nullif(trim(customer_name), '')").alias("customer_name"),
    upper(trim("customer_status")).alias("customer_status"),
    upper(trim("home_country")).alias("home_country"),
    "home_state",
    "home_city",
    upper(trim("customer_risk_level")).alias("customer_risk_level"),
    col("avg_monthly_spend").cast("double").alias("avg_monthly_spend"),
    col("avg_transaction_amount").cast("double").alias("avg_transaction_amount"),
    col("updated_at").cast("timestamp").alias("updated_at"),
)
customers = newest_row(customers, "customer_id")

customers = customers.withColumn(
    "error_code",
    when(col("customer_id").isNull(), "MISSING_CUSTOMER_ID")
    .when(col("customer_name").isNull(), "MISSING_CUSTOMER_NAME")
    .when(col("customer_risk_level").isNull(), "INVALID_RISK_LEVEL")
    .when(~col("customer_risk_level").isin("LOW", "MEDIUM", "HIGH", "CRITICAL"), "INVALID_RISK_LEVEL")
    .when(expr("avg_transaction_amount < 0 OR avg_monthly_spend < 0"), "NEGATIVE_AMOUNT")
)

save_good_and_bad(customers, "silver.customers")

# COMMAND ----------

merchants = spark.read.table("bronze.merchants").select(
    expr("nullif(trim(merchant_id), '')").alias("merchant_id"),
    expr("nullif(trim(merchant_name), '')").alias("merchant_name"),
    expr("nullif(upper(trim(merchant_category)), '')").alias("merchant_category"),
    "merchant_state",
    "merchant_city",
    upper(trim("merchant_risk_level")).alias("merchant_risk_level"),
    col("fraud_rate").cast("double").alias("fraud_rate"),
    col("chargeback_rate").cast("double").alias("chargeback_rate"),
    col("updated_at").cast("timestamp").alias("updated_at"),
)
merchants = newest_row(merchants, "merchant_id")

merchants = merchants.withColumn(
    "error_code",
    when(col("merchant_id").isNull(), "MISSING_MERCHANT_ID")
    .when(col("merchant_name").isNull(), "MISSING_MERCHANT_NAME")
    .when(col("merchant_category").isNull(), "MISSING_CATEGORY")
    .when(col("merchant_risk_level").isNull(), "INVALID_RISK_LEVEL")
    .when(~col("merchant_risk_level").isin("LOW", "MEDIUM", "HIGH"), "INVALID_RISK_LEVEL")
    .when(expr("fraud_rate NOT BETWEEN 0 AND 1 OR chargeback_rate NOT BETWEEN 0 AND 1"), "INVALID_RATE")
)

save_good_and_bad(merchants, "silver.merchants")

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

# The model cannot learn from a payment with a missing value, so we leave those out
complete = fraud_labels.dropna()
complete.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("silver.fraud_labels")
print("Past payments saved:", complete.count(), "- left out:", fraud_labels.count() - complete.count())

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
