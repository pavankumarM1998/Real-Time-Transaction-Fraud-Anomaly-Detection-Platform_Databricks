# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # 5. Bronze: check the new files and save the raw payments
# MAGIC 1. Look at each new file in `incoming`. A good file moves to `accepted`, a bad one to `rejected`.
# MAGIC 2. **Auto Loader** reads the accepted files as a stream and adds their rows to `bronze.transactions`.
# MAGIC
# MAGIC **Safe to run again:** each file is read only once.

# COMMAND ----------

import os
import re
import shutil
from datetime import datetime, timezone

catalog = "fraud_detection"
spark.sql(f"USE CATALOG {catalog}")

incoming_folder = f"/Volumes/{catalog}/bronze/incoming"
accepted_folder = f"/Volumes/{catalog}/bronze/files/accepted"
rejected_folder = f"/Volumes/{catalog}/bronze/files/rejected"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: what does a good file look like?
# MAGIC - The name is `transactions_<date>_<time>_<number>.csv`, or `transactions_initial_<date>_<number>.csv` for the first load.
# MAGIC - We have not received a file with this name before.
# MAGIC - It has these 14 columns, in this order, and at least one payment.

# COMMAND ----------

name_rule = r"transactions_(initial_\d{8}_\d{3}|\d{8}_\d{6}_\d{3})\.csv"

expected_columns = [
    "transaction_id", "customer_id", "merchant_id", "transaction_timestamp",
    "amount", "currency_code", "payment_method", "merchant_category",
    "transaction_status", "device_id", "ip_address", "latitude", "longitude", "country_code",
]


def find_problem(file_name, columns, payment_rows):
    """Return what is wrong with a file, or None if it is good."""
    if not re.fullmatch(name_rule, file_name):
        return "WRONG_FILE_NAME"
    if os.path.exists(f"{accepted_folder}/{file_name}"):
        return "FILE_ALREADY_RECEIVED"
    if columns != expected_columns:
        return "WRONG_COLUMNS"
    if payment_rows == 0:
        return "NO_PAYMENTS"
    return None

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: check every new file
# MAGIC The result for each file is saved in `control.file_log`.

# COMMAND ----------

file_results = []

for file_name in sorted(os.listdir(incoming_folder)):
    path = f"{incoming_folder}/{file_name}"
    arrived_at = datetime.fromtimestamp(os.path.getmtime(path), timezone.utc)

    with open(path, encoding="utf-8-sig", errors="replace") as file:
        columns = file.readline().strip().split(",")
        payment_rows = sum(1 for line in file if line.strip())

    problem = find_problem(file_name, columns, payment_rows)
    status = "REJECTED" if problem else "ACCEPTED"
    new_folder = rejected_folder if problem else accepted_folder

    shutil.copyfile(path, f"{new_folder}/{file_name}")
    os.remove(path)

    file_results.append([file_name, status, problem, payment_rows, arrived_at, datetime.now(timezone.utc)])
    print(status, file_name, "-", payment_rows, "payments", problem or "")

if file_results:
    log = spark.createDataFrame(
        file_results,
        "file_name STRING, status STRING, reason STRING, payment_rows BIGINT, arrived_at TIMESTAMP, checked_at TIMESTAMP",
    )
    log.write.mode("append").saveAsTable("control.file_log")
else:
    print("No new files")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: read the accepted files as a stream
# MAGIC First we create an empty table. If the table is new, we also clear the list of files already read, so that every file is loaded.
# MAGIC
# MAGIC Every column is text here. A strange value is never lost, and silver decides what to do with it.

# COMMAND ----------

checkpoint_folder = f"/Volumes/{catalog}/bronze/checkpoints/transactions"

if not spark.catalog.tableExists("bronze.transactions"):
    dbutils.fs.rm(checkpoint_folder, recurse=True)

text_columns = ", ".join(f"{column} STRING" for column in expected_columns)

spark.sql(f"""
    CREATE TABLE IF NOT EXISTS bronze.transactions (
        {text_columns},
        payment_source STRING,
        source_file STRING,
        loaded_at TIMESTAMP
    )
""")

# COMMAND ----------

# MAGIC %md
# MAGIC **Auto Loader** (`cloudFiles`) finds the new files and adds them to the table. `availableNow` means: read everything that is waiting, then stop.

# COMMAND ----------

new_payments = (
    spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "csv")
    .option("header", "true")
    .schema(text_columns)
    .load(accepted_folder)
)

new_payments = new_payments.selectExpr(
    "*",
    "CASE WHEN _metadata.file_name LIKE 'transactions_initial%' THEN 'initial' ELSE 'live' END AS payment_source",
    "_metadata.file_name AS source_file",
    "_metadata.file_modification_time AS loaded_at",
)

stream = (
    new_payments.writeStream
    .option("checkpointLocation", checkpoint_folder)
    .trigger(availableNow=True)
    .toTable("bronze.transactions")
)
stream.awaitTermination()

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT payment_source, COUNT(DISTINCT source_file) AS files, COUNT(*) AS payments, MAX(loaded_at) AS newest_file
# MAGIC FROM bronze.transactions
# MAGIC GROUP BY payment_source
