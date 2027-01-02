# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # 6. Silver: clean the payments
# MAGIC - `silver.transactions`: good payments, with the correct type for each column
# MAGIC - `silver.transactions_quarantine`: bad payments, kept with the reason, so that nothing disappears
# MAGIC
# MAGIC **Safe to run again:** both tables are rebuilt from bronze, so the result is the same every time.

# COMMAND ----------

from pyspark.sql import Window
from pyspark.sql.functions import col, expr, lit, row_number, trim, upper, when

catalog = "fraud_detection"
spark.sql(f"USE CATALOG {catalog}")


def save(df, table):
    """Create the table, or replace it if it is already there."""
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(table)
    print("Saved", table, "-", spark.read.table(table).count(), "rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: tidy the text
# MAGIC Remove extra spaces, and turn an empty text into NULL (no value).

# COMMAND ----------

tidy = spark.read.table("bronze.transactions")

id_columns = ["transaction_id", "customer_id", "merchant_id", "device_id", "ip_address"]
code_columns = ["currency_code", "payment_method", "merchant_category", "transaction_status", "country_code"]

for column in id_columns + code_columns:
    tidy = tidy.withColumn(column, when(trim(column) != "", trim(column)))

for column in code_columns:
    tidy = tidy.withColumn(column, upper(column))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: give the columns their types
# MAGIC `try_cast` gives NULL when a value does not fit, instead of stopping with an error. We keep the original text too, for the quarantine table.

# COMMAND ----------

typed = (
    tidy
    .withColumn("timestamp_text", col("transaction_timestamp"))
    .withColumn("amount_text", col("amount"))
    .withColumn("transaction_timestamp", expr("try_cast(timestamp_text AS TIMESTAMP)"))
    .withColumn("amount", expr("try_cast(amount_text AS DECIMAL(12, 2))"))
    .withColumn("latitude", expr("try_cast(latitude AS DOUBLE)"))
    .withColumn("longitude", expr("try_cast(longitude AS DOUBLE)"))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: check each payment
# MAGIC The first problem found becomes the `error_code`. A good payment has none.

# COMMAND ----------

known_customers = spark.read.table("silver.customers").select("customer_id", lit(True).alias("customer_found"))
known_merchants = spark.read.table("silver.merchants").select("merchant_id", lit(True).alias("merchant_found"))

checked = typed.join(known_customers, "customer_id", "left")
checked = checked.join(known_merchants, "merchant_id", "left")

checked = checked.withColumn(
    "error_code",
    when(col("transaction_id").isNull(), "MISSING_TRANSACTION_ID")
    .when(col("customer_id").isNull(), "MISSING_CUSTOMER_ID")
    .when(col("merchant_id").isNull(), "MISSING_MERCHANT_ID")
    .when(col("transaction_timestamp").isNull(), "INVALID_TRANSACTION_TIMESTAMP")
    .when(col("amount").isNull(), "INVALID_AMOUNT")
    .when(col("amount") <= 0, "NON_POSITIVE_AMOUNT")
    .when(expr("transaction_status IS NULL OR transaction_status NOT IN ('SUCCESS', 'FAILED', 'DECLINED', 'PENDING')"),
          "INVALID_TRANSACTION_STATUS")
    .when(expr("currency_code IS NULL OR currency_code != 'INR'"), "UNSUPPORTED_CURRENCY")
    .when(col("customer_found").isNull(), "UNKNOWN_CUSTOMER")
    .when(col("merchant_found").isNull(), "UNKNOWN_MERCHANT")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: find duplicates
# MAGIC If the same payment was sent twice, we number the copies. The first copy is the good one, and the others go to quarantine.

# COMMAND ----------

first_copy_first = Window.partitionBy("transaction_id").orderBy(
    "loaded_at", "source_file", "transaction_timestamp", "amount", "merchant_id"
)

good = checked.filter("error_code IS NULL")
good = good.withColumn("copy_number", row_number().over(first_copy_first))

duplicates = good.filter("copy_number > 1").withColumn("error_code", lit("DUPLICATE_TRANSACTION"))
good = good.filter("copy_number = 1")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: save both tables

# COMMAND ----------

save(
    good.select(
        "transaction_id", "customer_id", "merchant_id", "transaction_timestamp", "amount",
        "currency_code", "payment_method", "merchant_category", "transaction_status",
        "device_id", "ip_address", "latitude", "longitude", "country_code",
        "payment_source", "source_file", "loaded_at",
    ),
    "silver.transactions",
)

# COMMAND ----------

bad = checked.filter("error_code IS NOT NULL").unionByName(duplicates.drop("copy_number"))

save(
    bad.select(
        "error_code", "transaction_id", "customer_id", "merchant_id", "timestamp_text", "amount_text",
        "currency_code", "transaction_status", "payment_source", "source_file", "loaded_at",
    ),
    "silver.transactions_quarantine",
)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT error_code, COUNT(*) AS payments
# MAGIC FROM silver.transactions_quarantine
# MAGIC GROUP BY error_code
