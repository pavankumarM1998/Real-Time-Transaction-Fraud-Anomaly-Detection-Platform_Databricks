# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # 6. Silver: clean the payments as a stream
# MAGIC - `silver.transactions`: good payments, with the correct type for each column
# MAGIC - `silver.transactions_quarantine`: bad payments, kept with the reason, so that nothing disappears
# MAGIC
# MAGIC This notebook reads `bronze.transactions` as a **stream**. Databricks remembers how far it has read, so each run cleans only the payments that are new.
# MAGIC
# MAGIC **Safe to run again:** if there is nothing new, nothing changes. If a run stops halfway, the next one continues from the same place.

# COMMAND ----------

import os

from pyspark.sql import Window
from pyspark.sql.functions import col, expr, lit, row_number, trim, upper, when

catalog = "fraud_detection"
spark.sql(f"USE CATALOG {catalog}")

good_table = f"{catalog}.silver.transactions"
bad_table = f"{catalog}.silver.transactions_quarantine"

# The stream keeps its notes in this folder. A new bronze table gets a new folder.
bronze_id = spark.sql("DESCRIBE DETAIL bronze.transactions").first().id
checkpoint_folder = f"/Volumes/{catalog}/bronze/checkpoints/silver_{bronze_id}"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: create the two tables
# MAGIC The **checkpoint** is the folder where the stream notes how far it has read. If there are no notes yet, or if one of the two tables is missing, we start from zero: everything is cleared and read again from bronze.

# COMMAND ----------

has_notes = os.path.exists(checkpoint_folder)
has_tables = spark.catalog.tableExists(good_table) and spark.catalog.tableExists(bad_table)

if not (has_notes and has_tables):
    spark.sql(f"DROP TABLE IF EXISTS {good_table}")
    spark.sql(f"DROP TABLE IF EXISTS {bad_table}")
    dbutils.fs.rm(checkpoint_folder, recurse=True)

spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {good_table} (
        transaction_id STRING, customer_id STRING, merchant_id STRING,
        transaction_timestamp TIMESTAMP, amount DECIMAL(12, 2), currency_code STRING,
        payment_method STRING, merchant_category STRING, transaction_status STRING,
        device_id STRING, ip_address STRING, latitude DOUBLE, longitude DOUBLE, country_code STRING,
        payment_source STRING, source_file STRING, loaded_at TIMESTAMP
    )
""")

spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {bad_table} (
        error_code STRING, transaction_id STRING, customer_id STRING, merchant_id STRING,
        timestamp_text STRING, amount_text STRING, currency_code STRING, transaction_status STRING,
        payment_source STRING, source_file STRING, loaded_at TIMESTAMP
    )
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: read the new payments and tidy the text
# MAGIC `readStream` gives us only the payments we have not read before. Then we remove extra spaces, and turn an empty text into NULL (no value).
# MAGIC
# MAGIC `skipChangeCommits` means: if somebody deletes old rows from bronze, the stream goes on and does not stop with an error.

# COMMAND ----------

tidy = spark.readStream.option("skipChangeCommits", "true").table("bronze.transactions")

id_columns = ["transaction_id", "customer_id", "merchant_id", "device_id", "ip_address"]
code_columns = ["currency_code", "payment_method", "merchant_category", "transaction_status", "country_code"]

for column in id_columns + code_columns:
    tidy = tidy.withColumn(column, when(trim(column) != "", trim(column)))

for column in code_columns:
    tidy = tidy.withColumn(column, upper(column))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: give the columns their types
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
# MAGIC ## Step 4: check each payment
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
    .when(col("transaction_status").isNull(), "INVALID_TRANSACTION_STATUS")
    .when(~col("transaction_status").isin("SUCCESS", "FAILED", "DECLINED", "PENDING"), "INVALID_TRANSACTION_STATUS")
    .when(expr("currency_code IS NULL OR currency_code != 'INR'"), "UNSUPPORTED_CURRENCY")
    .when(col("customer_found").isNull(), "UNKNOWN_CUSTOMER")
    .when(col("merchant_found").isNull(), "UNKNOWN_MERCHANT")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: how to save a group of payments
# MAGIC A stream works in small groups, called **batches**. For each batch Databricks calls this function. It saves the good payments in silver and the rest in quarantine.
# MAGIC
# MAGIC A payment is a **duplicate** if the same ID is in the batch twice, or if it came before in another file. The first copy is the good one.

# COMMAND ----------

first_copy_first = Window.partitionBy("transaction_id").orderBy(
    "loaded_at", "source_file", "transaction_timestamp", "amount", "merchant_id"
)


def save_payments(batch, batch_number):
    spark = batch.sparkSession

    # Find the duplicates
    saved_before = spark.read.table(good_table).select("transaction_id", col("source_file").alias("first_file"))
    good = (
        batch.filter("error_code IS NULL")
        .withColumn("copy_number", row_number().over(first_copy_first))
        .join(saved_before, "transaction_id", "left")
        .withColumn("is_old", expr("coalesce(first_file != source_file, false)"))
        .withColumn("is_duplicate", expr("copy_number > 1 OR is_old"))
    )
    duplicates = good.filter("is_duplicate").withColumn("error_code", lit("DUPLICATE_TRANSACTION"))

    # Good payments: MERGE adds a payment only if it is not there yet
    good.filter("NOT is_duplicate").createOrReplaceTempView("good_payments")
    columns = ", ".join(spark.read.table(good_table).columns)
    spark.sql(f"""
        MERGE INTO {good_table} AS saved
        USING (SELECT {columns} FROM good_payments) AS new
        ON saved.transaction_id = new.transaction_id
        WHEN NOT MATCHED THEN INSERT *
    """)

    # Bad payments: the two txn options stop the same batch from being saved twice
    bad = batch.filter("error_code IS NOT NULL").unionByName(duplicates, allowMissingColumns=True)
    (
        bad.select(spark.read.table(bad_table).columns)
        .write.mode("append")
        .option("txnAppId", "silver_quarantine")
        .option("txnVersion", batch_number)
        .saveAsTable(bad_table)
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: start the stream
# MAGIC `availableNow` means: clean everything that is waiting, then stop.

# COMMAND ----------

stream = (
    checked.writeStream
    .foreachBatch(save_payments)
    .option("checkpointLocation", checkpoint_folder)
    .trigger(availableNow=True)
    .start()
)
stream.awaitTermination()

print("Good payments:", spark.read.table(good_table).count())
print("In quarantine:", spark.read.table(bad_table).count())

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT error_code, COUNT(*) AS payments
# MAGIC FROM silver.transactions_quarantine
# MAGIC GROUP BY error_code
