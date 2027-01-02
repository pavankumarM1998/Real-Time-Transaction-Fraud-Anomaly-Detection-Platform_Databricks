# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # 10. Recovery tests: what if something goes wrong?
# MAGIC This notebook breaks things on purpose and checks that the live job handles them:
# MAGIC
# MAGIC | Test | What should happen |
# MAGIC |---|---|
# MAGIC | A file with one good and one bad payment | The good one is scored, the bad one goes to quarantine |
# MAGIC | The same payments in a second file | They count only once |
# MAGIC | A file name we have already received | The file is rejected |
# MAGIC | A file without the `amount` column | The file is rejected |
# MAGIC | A file with a wrong name | The file is rejected |
# MAGIC | The model is not available | The rules decide alone |
# MAGIC | A step stops before it has saved everything | The next run repairs it, and nothing is counted twice |
# MAGIC | The whole silver table is deleted | The next run builds it again from bronze, and no score changes |
# MAGIC
# MAGIC Run it by hand. It takes 12 to 20 minutes, because it waits for the live job, just like a real payment. **The test payments are deleted at the end.**

# COMMAND ----------

import os
import time
from datetime import datetime, timezone

catalog = "fraud_detection"
spark.sql(f"USE CATALOG {catalog}")

incoming_folder = f"/Volumes/{catalog}/bronze/incoming"
files_folder = f"/Volumes/{catalog}/bronze/files"

now = datetime.now(timezone.utc)
day = now.strftime("%Y%m%d")
clock = now.strftime("%H%M%S")
test_id = f"TEST{day}{clock}"     # every test payment ID starts with this
results = []

# COMMAND ----------

header = (
    "transaction_id,customer_id,merchant_id,transaction_timestamp,amount,currency_code,payment_method,"
    "merchant_category,transaction_status,device_id,ip_address,latitude,longitude,country_code"
)


def payment(number, amount):
    """One payment as a line of CSV text."""
    return (
        f"{test_id}_{number},CUST000050,MER00015,{now:%Y-%m-%d %H:%M:%S},{amount},INR,UPI,"
        "GROCERY,SUCCESS,DEV0000501,10.0.0.1,19.076,72.8777,IN"
    )


def send(file_name, lines):
    """Save a file in the incoming folder, like the web page does."""
    with open(f"{incoming_folder}/{file_name}", "w") as file:
        file.write("\n".join(lines) + "\n")
    print("Sent", file_name)


def number(query):
    """Run a query that returns one number."""
    return spark.sql(query).first()[0]


def check(test, expected, actual):
    """Compare two values and remember the result."""
    status = "PASS" if expected == actual else "FAIL"
    results.append([test, str(expected), str(actual), status])
    print(status, "-", test, "- expected", expected, "- actual", actual)


def wait_for_live_job(sent_at):
    """Wait until the live job has read the new files and finished its last step."""
    for _ in range(90):
        finished = number(f"""
            SELECT COUNT(*) FROM control.reconciliation_results
            WHERE checked_at > (SELECT MAX(checked_at) FROM control.file_log WHERE checked_at > '{sent_at}')
        """)
        if finished > 0 and not os.listdir(incoming_folder):
            print("The live job has finished")
            return
        time.sleep(10)
    raise Exception("The live job did not finish in 15 minutes. Is its trigger switched on?")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Send the test files

# COMMAND ----------

sent_at = number("SELECT current_timestamp()")

first_file = f"transactions_{day}_{clock}_001.csv"
send(first_file, [header, payment(1, 500), payment(2, -500)])

# The same payments again, in another file
send(f"transactions_{day}_{clock}_002.csv", [header, payment(1, 500), payment(2, -500)])

# No amount column
send(f"transactions_{day}_{clock}_003.csv", [header.replace("amount,", ""), payment(3, 500)])

# A wrong name
send(f"payments_{test_id}.csv", [header, payment(4, 500)])

# COMMAND ----------

wait_for_live_job(sent_at)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Check what happened

# COMMAND ----------

gold = "gold.fraud_transaction_decisions"
quarantine = "silver.transactions_quarantine"

check("Good payment is in gold once", 1, number(f"SELECT COUNT(*) FROM {gold} WHERE transaction_id = '{test_id}_1'"))
check("Good payment was scored by the model", "model and rules",
      spark.sql(f"SELECT MAX(scored_by) FROM {gold} WHERE transaction_id = '{test_id}_1'").first()[0])
check("Second copy is in quarantine as a duplicate", 1,
      number(f"SELECT COUNT(*) FROM {quarantine} WHERE transaction_id = '{test_id}_1' AND error_code = 'DUPLICATE_TRANSACTION'"))
check("Negative amount is in quarantine, both times", 2,
      number(f"SELECT COUNT(*) FROM {quarantine} WHERE transaction_id = '{test_id}_2' AND error_code = 'NON_POSITIVE_AMOUNT'"))
check("Negative amount is not in gold", 0, number(f"SELECT COUNT(*) FROM {gold} WHERE transaction_id = '{test_id}_2'"))


def reject_reason(file_name):
    row = spark.sql(f"""
        SELECT reason FROM control.file_log
        WHERE file_name = '{file_name}' AND status = 'REJECTED'
    """).first()
    return row.reason if row else "not rejected"


check("File without the amount column", "WRONG_COLUMNS", reject_reason(f"transactions_{day}_{clock}_003.csv"))
check("File with a wrong name", "WRONG_FILE_NAME", reject_reason(f"payments_{test_id}.csv"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Switch the model off
# MAGIC We also send a file name that was used before. The model is switched on again even if a step here fails.

# COMMAND ----------

active_version = number("SELECT MAX(model_version) FROM control.model_status WHERE is_active")
sent_at = number("SELECT current_timestamp()")

spark.sql("UPDATE control.model_status SET is_active = false")

try:
    send(f"transactions_{day}_{clock}_004.csv", [header, payment(5, 60000)])
    send(first_file, [header, payment(6, 500)])
    wait_for_live_job(sent_at)
finally:
    spark.sql(f"UPDATE control.model_status SET is_active = (model_version = {active_version})")
    print("Model version", active_version, "is active again")

# COMMAND ----------

check("Without a model, the rules decide", "rules only",
      spark.sql(f"SELECT MAX(scored_by) FROM {gold} WHERE transaction_id = '{test_id}_5'").first()[0])
check("The large payment is sent for review", "REVIEW",
      spark.sql(f"SELECT MAX(decision) FROM {gold} WHERE transaction_id = '{test_id}_5'").first()[0])
check("File name that was used before", "FILE_ALREADY_RECEIVED", reject_reason(first_file))

# COMMAND ----------

# MAGIC %md
# MAGIC ## A step stops halfway, and a table is lost
# MAGIC We take the good payment out of gold, as if `08_gold` had stopped halfway. We also delete the whole silver table. Then we run all the live steps again, without any new file. Everything must come back, no table may grow, and no score may change.

# COMMAND ----------

def count_rows():
    """The number of rows in each table of the live job."""
    tables = ["bronze.transactions", "silver.transactions", quarantine, "silver.transaction_scores", gold]
    return [number(f"SELECT COUNT(*) FROM {table}") for table in tables]


rows_before = count_rows()
last_score_before = number("SELECT MAX(scored_at) FROM silver.transaction_scores")

spark.sql(f"DELETE FROM {gold} WHERE transaction_id = '{test_id}_1'")
spark.sql("DROP TABLE silver.transactions")

for step in ["05_bronze", "06_silver", "07_score", "08_gold", "09_reconciliation"]:
    dbutils.notebook.run(f"./{step}", 600)

check("The lost payment is back in gold", 1, number(f"SELECT COUNT(*) FROM {gold} WHERE transaction_id = '{test_id}_1'"))
check("Silver is back, and no table has grown", rows_before, count_rows())
check("No payment was scored again", last_score_before, number("SELECT MAX(scored_at) FROM silver.transaction_scores"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Every reconciliation check must have passed during the tests

# COMMAND ----------

check("Failed reconciliation checks", 0, number(f"""
    SELECT COUNT(*) FROM control.reconciliation_results
    WHERE checked_at > '{now:%Y-%m-%d %H:%M:%S}' AND status = 'FAIL'
"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Delete the test payments and files

# COMMAND ----------

for table in ["bronze.transactions", "silver.transactions", "silver.transactions_quarantine",
              "silver.transaction_scores", "gold.fraud_transaction_decisions"]:
    spark.sql(f"DELETE FROM {table} WHERE startswith(transaction_id, '{test_id}')")

spark.sql(f"DELETE FROM control.file_log WHERE file_name LIKE 'transactions_{day}_{clock}_%' OR file_name = 'payments_{test_id}.csv'")

for folder in ["accepted", "rejected"]:
    for file_name in os.listdir(f"{files_folder}/{folder}"):
        if f"{day}_{clock}_" in file_name or test_id in file_name:
            os.remove(f"{files_folder}/{folder}/{file_name}")

# The summaries still count the test customer, so we rebuild them
dbutils.notebook.run("./08_gold", 600)

# COMMAND ----------

display(spark.createDataFrame(results, "test STRING, expected STRING, actual STRING, status STRING"))

failed = [row[0] for row in results if row[3] == "FAIL"]

if failed:
    raise Exception(f"{len(failed)} tests failed: {failed}")

print("All", len(results), "tests passed")
