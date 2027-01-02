# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # 13. How would this work on real payments?
# MAGIC The payments in this project are simulated, and their fraud is easy to recognise. Banks do not publish real customer payments. But there is one well-known public file of **real card payments**, in which the details are hidden.
# MAGIC
# MAGIC Here we train the same kind of model on it, to see honest numbers.
# MAGIC
# MAGIC | | This project | Real card payments |
# MAGIC |---|---|---|
# MAGIC | Payments | 250,000 | 284,807, by European cardholders on two days in September 2013 |
# MAGIC | Fraud | 2.5% | 0.17% |
# MAGIC | What we know | customer, merchant, time, country, amount | the amount, and 28 numbers without a name (`v1` to `v28`) |
# MAGIC
# MAGIC Customers and merchants are hidden, so we cannot use velocity or the seven rules. This is a test of the **training method** only. It does not change the live job.
# MAGIC
# MAGIC **Get the file once:** download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). In **Catalog**, open `fraud_detection` > `bronze` > `files`, create the folder `real_payments` and upload the file there. Source: Worldline and the Machine Learning Group of ULB.

# COMMAND ----------

import os

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

catalog = "fraud_detection"
path = f"/Volumes/{catalog}/bronze/files/real_payments/creditcard.csv"

if not os.path.exists(path):
    raise Exception("The file is not there yet. The text above says where to get it.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: read the file and split it by time
# MAGIC Just like in `03_train_model`: the oldest 60% to learn, the next 20% to choose the threshold, and the newest 20% to test.

# COMMAND ----------

real = spark.read.option("header", "true").option("inferSchema", "true").csv(path).toPandas()
real.columns = [column.lower() for column in real.columns]
real = real.sort_values("time", kind="stable").rename(columns={"class": "is_fraud"})

features = [column for column in real.columns if column not in ("time", "is_fraud")]

first_cut = int(len(real) * 0.60)
second_cut = int(len(real) * 0.80)

train = real[:first_cut]
validation = real[first_cut:second_cut]
test = real[second_cut:]

print(len(real), "payments,", real["is_fraud"].sum(), "of them fraud")
print("In the test part:", len(test), "payments,", test["is_fraud"].sum(), "of them fraud")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: train the same kind of model

# COMMAND ----------

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
])
model.fit(train[features], train["is_fraud"])

validation_probability = model.predict_proba(validation[features])[:, 1]
test_probability = model.predict_proba(test[features])[:, 1]

print("PR-AUC:", round(average_precision_score(test["is_fraud"], test_probability), 3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: how much fraud do we want to catch?
# MAGIC On real payments this is a real choice. The more fraud we want to catch, the more normal customers we disturb.

# COMMAND ----------

precisions, recalls, thresholds = precision_recall_curve(validation["is_fraud"], validation_probability)
results = []

for goal in [0.95, 0.90, 0.80, 0.70]:
    # Among the thresholds that reach the goal, take the one with the fewest false alarms
    good = [(precision, threshold) for precision, recall, threshold in zip(precisions, recalls, thresholds)
            if recall >= goal]
    threshold = max(good)[1]

    flagged = test_probability >= threshold
    caught = int((flagged & (test["is_fraud"] == 1)).sum())
    results.append([
        f"{goal:.0%}",
        f"{caught} of {test['is_fraud'].sum()}",
        int(flagged.sum()) - caught,
        f"{caught / flagged.sum():.0%}",
    ])

display(spark.createDataFrame(
    results, "goal STRING, fraud_caught STRING, false_alarms INT, alarms_that_were_right STRING"
))

# COMMAND ----------

# MAGIC %md
# MAGIC ## What we learn from this
# MAGIC - The method works on real payments too, but the numbers are clearly lower than on the simulated ones.
# MAGIC - Catching almost all fraud gives thousands of false alarms. A bank would choose a goal in the middle.
# MAGIC - That is why this project sends unsure payments to **REVIEW**, and uses velocity and rules besides the model.
