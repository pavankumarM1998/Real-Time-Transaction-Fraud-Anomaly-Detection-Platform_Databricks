# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # 3. Train the fraud model
# MAGIC The model learns from 250,000 past payments what fraud looks like. It then gives every new payment a **fraud probability** from 0 to 1.
# MAGIC
# MAGIC **Safe to run again:** each run saves a new version. The live job uses a new version only if it passes the quality check at the end.

# COMMAND ----------

import mlflow
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

catalog = "fraud_detection"
spark.sql(f"USE CATALOG {catalog}")

model_name = f"{catalog}.ml.fraud_detection_model"

# COMMAND ----------

# MAGIC %md
# MAGIC ## What the model looks at
# MAGIC The live job works out the same six numbers for each new payment. Training and live scoring must always use the same ones.

# COMMAND ----------

features = [
    "amount",                  # amount of this payment
    "amount_vs_customer_avg",  # how many times the customer's usual amount
    "velocity_5m",             # other payments by the customer in the last 5 minutes
    "velocity_30m",            # other payments by the customer in the last 30 minutes
    "fraud_rate",              # share of the merchant's past payments that were fraud
    "chargeback_rate",         # share of the merchant's past payments that were taken back
]

history = spark.sql("""
    SELECT
        l.transaction_timestamp,
        l.amount,
        l.amount_vs_customer_avg,
        l.velocity_5m,
        l.velocity_30m,
        m.fraud_rate,
        m.chargeback_rate,
        l.is_fraud
    FROM silver.fraud_labels l
    JOIN silver.merchants m ON m.merchant_id = l.merchant_id
    ORDER BY l.transaction_timestamp, l.transaction_id
""").toPandas()

print(len(history), "past payments,", history["is_fraud"].sum(), "of them fraud")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Split by time
# MAGIC In real life a model learns from the past and is used on the future, so we split the payments by date:
# MAGIC
# MAGIC | Part | Used to |
# MAGIC |---|---|
# MAGIC | Oldest 60% | teach the model |
# MAGIC | Next 20% | choose the threshold |
# MAGIC | Newest 20% | test the model on payments it has never seen |

# COMMAND ----------

first_cut = int(len(history) * 0.60)
second_cut = int(len(history) * 0.80)

train = history[:first_cut]
validation = history[first_cut:second_cut]
test = history[second_cut:]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Train
# MAGIC - `StandardScaler` puts all numbers on the same scale.
# MAGIC - `class_weight="balanced"` makes the few fraud payments count as much as the many normal ones.

# COMMAND ----------

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
])

model.fit(train[features], train["is_fraud"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Choose the threshold
# MAGIC At what probability do we call a payment suspected fraud? We want to catch at least 95% of fraud. Among the thresholds that do, we take the one with the fewest false alarms.

# COMMAND ----------

validation_probability = model.predict_proba(validation[features])[:, 1]

precisions, recalls, thresholds = precision_recall_curve(validation["is_fraud"], validation_probability)

best_precision = 0
decision_threshold = 0.5

for precision, recall, threshold in zip(precisions, recalls, thresholds):
    if recall >= 0.95 and precision > best_precision:
        best_precision = precision
        decision_threshold = float(threshold)

print("Decision threshold:", round(decision_threshold, 4))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Test on payments the model has never seen
# MAGIC - **Precision:** of the payments we flag, how many are really fraud?
# MAGIC - **Recall:** of the real fraud, how much do we catch?
# MAGIC - **F1:** precision and recall in one number.
# MAGIC - **PR-AUC** and **ROC-AUC:** how good the model is over all thresholds. 1.0 is perfect.
# MAGIC
# MAGIC The data is simulated, and its fraud is easy to recognise. Expect lower numbers on real payments.

# COMMAND ----------

test_probability = model.predict_proba(test[features])[:, 1]
test_flagged = test_probability >= decision_threshold

test_precision = float(precision_score(test["is_fraud"], test_flagged))
test_recall = float(recall_score(test["is_fraud"], test_flagged))
test_f1 = float(f1_score(test["is_fraud"], test_flagged))
test_pr_auc = float(average_precision_score(test["is_fraud"], test_probability))
test_roc_auc = float(roc_auc_score(test["is_fraud"], test_probability))

normal_ok, false_alarms, missed_fraud, caught_fraud = confusion_matrix(test["is_fraud"], test_flagged).ravel()

print("Precision:", round(test_precision, 4))
print("Recall:   ", round(test_recall, 4))
print("F1:       ", round(test_f1, 4))
print("PR-AUC:   ", round(test_pr_auc, 4))
print("ROC-AUC:  ", round(test_roc_auc, 4))
print("Fraud caught:", caught_fraud, "- fraud missed:", missed_fraud, "- false alarms:", false_alarms)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Save the model
# MAGIC **MLflow** keeps every version with its settings and results.

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment("/Shared/fraud_detection_model")

with mlflow.start_run(run_name="fraud_logistic_regression"):
    mlflow.log_param("features", ", ".join(features))
    mlflow.log_param("split", "by time: 60% train, 20% validation, 20% test")
    mlflow.log_metric("decision_threshold", decision_threshold)
    mlflow.log_metric("test_precision", test_precision)
    mlflow.log_metric("test_recall", test_recall)
    mlflow.log_metric("test_f1", test_f1)
    mlflow.log_metric("test_pr_auc", test_pr_auc)
    mlflow.log_metric("test_roc_auc", test_roc_auc)

    saved_model = mlflow.sklearn.log_model(
        model,
        name="model",
        signature=infer_signature(train[features], model.predict_proba(train[features])),
        pyfunc_predict_fn="predict_proba",  # answer with a probability, and not only with yes or no
    )

registered = mlflow.register_model(saved_model.model_uri, model_name)
model_version = int(registered.version)

print("Saved", model_name, "version", model_version)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Quality check: may the live job use it?
# MAGIC A new version becomes active only if it catches at least 90% of fraud and at least 90% of its alarms are right. If not, the live job keeps using the version it has.

# COMMAND ----------

good_enough = test_precision >= 0.90 and test_recall >= 0.90
status = "APPROVED" if good_enough else "REJECTED"

# Running this cell again does not add the same version twice
spark.sql(f"""
    INSERT INTO control.model_status
    SELECT {model_version}, '{status}', false, {decision_threshold},
           {test_precision}, {test_recall}, {test_pr_auc}, current_timestamp()
    WHERE NOT EXISTS (SELECT 1 FROM control.model_status WHERE model_version = {model_version})
""")

# One statement switches the old version off and the new one on at the same moment
if good_enough:
    spark.sql(f"UPDATE control.model_status SET is_active = (model_version = {model_version})")

print("Version", model_version, "is", status)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM control.model_status ORDER BY model_version DESC
