# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # 1. Setup
# MAGIC Creates the places where the data will live:
# MAGIC
# MAGIC | Schema | What it holds |
# MAGIC |---|---|
# MAGIC | `bronze` | Raw data, exactly as it arrived |
# MAGIC | `silver` | Clean payments, bad payments and fraud scores |
# MAGIC | `gold` | Final decisions, reports and the chat |
# MAGIC | `control` | Logs: files received, models used, reconciliation results |
# MAGIC | `ml` | The fraud model |
# MAGIC
# MAGIC `IF NOT EXISTS` means you can run these cells again without an error. If something is already there, it is left alone.

# COMMAND ----------

import glob
import os
import shutil

catalog = "fraud_detection"

spark.sql(f"CREATE CATALOG IF NOT EXISTS {catalog}")
spark.sql(f"USE CATALOG {catalog}")

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE SCHEMA IF NOT EXISTS bronze COMMENT 'Raw data, exactly as it arrived';
# MAGIC CREATE SCHEMA IF NOT EXISTS silver COMMENT 'Clean payments, bad payments and fraud scores';
# MAGIC CREATE SCHEMA IF NOT EXISTS gold COMMENT 'Final decisions, reports and the chat';
# MAGIC CREATE SCHEMA IF NOT EXISTS control COMMENT 'Logs: files received, models used, reconciliation results';
# MAGIC CREATE SCHEMA IF NOT EXISTS ml COMMENT 'The fraud model';

# COMMAND ----------

# MAGIC %md
# MAGIC A **volume** is a folder for files. We need three:
# MAGIC - `incoming`: new payment files arrive here. The live job watches this folder.
# MAGIC - `files`: files we have already looked at, in the folders `accepted`, `rejected` and `reference`
# MAGIC - `checkpoints`: Databricks notes here which files it has already read

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE VOLUME IF NOT EXISTS bronze.incoming;
# MAGIC CREATE VOLUME IF NOT EXISTS bronze.files;
# MAGIC CREATE VOLUME IF NOT EXISTS bronze.checkpoints;

# COMMAND ----------

files_folder = f"/Volumes/{catalog}/bronze/files"

for folder in ["accepted", "rejected", "reference"]:
    os.makedirs(f"{files_folder}/{folder}", exist_ok=True)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Copy the reference files
# MAGIC Customers, merchants and past payments with a fraud label come from the project's `data` folder.

# COMMAND ----------

for path in sorted(glob.glob("../data/reference/*.csv.gz")):
    shutil.copyfile(path, f"{files_folder}/reference/{os.path.basename(path)}")
    print("Copied", os.path.basename(path))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Log tables

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE TABLE IF NOT EXISTS control.file_log (
# MAGIC   file_name STRING,
# MAGIC   status STRING COMMENT 'ACCEPTED or REJECTED',
# MAGIC   reason STRING COMMENT 'Why the file was rejected',
# MAGIC   payment_rows BIGINT,
# MAGIC   arrived_at TIMESTAMP,
# MAGIC   checked_at TIMESTAMP
# MAGIC ) COMMENT 'One row per payment file received';
# MAGIC
# MAGIC CREATE TABLE IF NOT EXISTS control.model_status (
# MAGIC   model_version INT,
# MAGIC   status STRING COMMENT 'APPROVED, or REJECTED if the model was not good enough',
# MAGIC   is_active BOOLEAN COMMENT 'True for the one version the live job uses',
# MAGIC   decision_threshold DOUBLE COMMENT 'Payments at or above this fraud probability are suspected fraud',
# MAGIC   test_precision DOUBLE,
# MAGIC   test_recall DOUBLE,
# MAGIC   test_pr_auc DOUBLE,
# MAGIC   trained_at TIMESTAMP
# MAGIC ) COMMENT 'One row per trained model version';
# MAGIC
# MAGIC CREATE TABLE IF NOT EXISTS control.instant_decisions (
# MAGIC   transaction_id STRING,
# MAGIC   customer_id STRING,
# MAGIC   transaction_timestamp TIMESTAMP,
# MAGIC   amount DOUBLE,
# MAGIC   transaction_status STRING,
# MAGIC   decision STRING,
# MAGIC   fraud_score DOUBLE,
# MAGIC   scored_by STRING,
# MAGIC   answer_seconds DOUBLE COMMENT 'How long the instant check took',
# MAGIC   checked_at TIMESTAMP
# MAGIC ) COMMENT 'Answers that the web page gave within seconds';

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW SCHEMAS
