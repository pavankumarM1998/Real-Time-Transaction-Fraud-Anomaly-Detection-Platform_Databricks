# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # 4. Send the first payments
# MAGIC Puts 252,000 payments from the project's `data` folder into the `incoming` folder, as **one file**.
# MAGIC
# MAGIC From here on everything happens by itself: the live job sees the new file and starts within about a minute.
# MAGIC
# MAGIC **Safe to run again:** if the file has already been sent, nothing happens.
# MAGIC
# MAGIC *Why one file?* The live job counts how many payments a customer made in the last minutes. It can only count payments that have arrived, so these must arrive together.

# COMMAND ----------

import glob
import gzip
import os

catalog = "fraud_detection"

file_name = "transactions_initial_20261002_001.csv"
incoming_file = f"/Volumes/{catalog}/bronze/incoming/{file_name}"
accepted_file = f"/Volumes/{catalog}/bronze/files/accepted/{file_name}"

# COMMAND ----------

if os.path.exists(incoming_file) or os.path.exists(accepted_file):
    print("Already sent, nothing to do")
else:
    # Join the small files into one, with the header only once
    lines = []
    for path in sorted(glob.glob("../data/transactions/*.csv.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as file:
            header = file.readline()
            lines.extend(file.readlines())

    with open(incoming_file, "w", encoding="utf-8") as file:
        file.write(header)
        file.writelines(lines)

    print("Sent", len(lines), "payments")
