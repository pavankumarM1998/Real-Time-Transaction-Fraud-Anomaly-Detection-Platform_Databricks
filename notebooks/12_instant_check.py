# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
# MAGIC %md
# MAGIC # 12. Instant check: put the model online
# MAGIC The live job needs one to two minutes, because it does everything carefully. A shop cannot wait that long. So the web page also asks for an **instant decision**, which takes a second or two:
# MAGIC
# MAGIC 1. One SQL query counts the customer's last payments and applies the seven rules.
# MAGIC 2. The model gives the fraud probability.
# MAGIC
# MAGIC For step 2 the model must be online all the time. Databricks calls this a **model serving endpoint**: an address that the web page can ask.
# MAGIC
# MAGIC **Safe to run again:** if the active model is already online, nothing changes.

# COMMAND ----------

import time

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput

catalog = "fraud_detection"
spark.sql(f"USE CATALOG {catalog}")

model_name = f"{catalog}.ml.fraud_detection_model"
endpoint_name = f"{catalog}_model"
databricks = WorkspaceClient()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: put the active model online
# MAGIC - If there is no endpoint yet, we create it.
# MAGIC - If it has an older model, we give it the active one. The old model keeps answering until the new one is ready.
# MAGIC
# MAGIC `scale_to_zero_enabled` switches the endpoint off when nobody uses it, which saves compute. The first question after a break then takes longer.

# COMMAND ----------

active = spark.sql("SELECT model_version FROM control.model_status WHERE is_active").first()
if active is None:
    raise Exception("There is no active model. Run 03_train_model first.")

served_model = ServedEntityInput(
    entity_name=model_name,
    entity_version=str(active.model_version),
    workload_size="Small",
    scale_to_zero_enabled=True,
)


def version_online():
    """The model version that the endpoint has, or None if there is no endpoint yet."""
    if endpoint_name not in [endpoint.name for endpoint in databricks.serving_endpoints.list()]:
        return None
    endpoint = databricks.serving_endpoints.get(endpoint_name)
    config = endpoint.pending_config or endpoint.config
    return config.served_entities[0].entity_version


if version_online() is None:
    databricks.serving_endpoints.create(
        name=endpoint_name,
        config=EndpointCoreConfigInput(name=endpoint_name, served_entities=[served_model]),
    )
    print("Creating the endpoint with model version", active.model_version)
elif version_online() != str(active.model_version):
    databricks.serving_endpoints.update_config(name=endpoint_name, served_entities=[served_model])
    print("Changing the endpoint to model version", active.model_version)
else:
    print("Model version", active.model_version, "is already online")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: wait until it is ready
# MAGIC This usually takes a few minutes, because Databricks prepares a small server for the model.

# COMMAND ----------

endpoint = databricks.serving_endpoints.wait_get_serving_endpoint_not_updating(endpoint_name)
print("The endpoint is", endpoint.state.ready.value)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: ask it about one payment
# MAGIC A payment of 60,000 rupees by a customer who usually pays 1,500. The answer has two numbers: the probability that it is normal, and the probability that it is fraud.

# COMMAND ----------

payment = {
    "amount": 60000.0,
    "amount_vs_customer_avg": 40.0,
    "velocity_5m": 0.0,
    "velocity_30m": 0.0,
    "fraud_rate": 0.02,
    "chargeback_rate": 0.01,
}

started = time.time()
answer = databricks.serving_endpoints.query(name=endpoint_name, dataframe_records=[payment])

print("Fraud probability:", round(answer.predictions[0][1], 4))
print("Answer after", round(time.time() - started, 2), "seconds")
