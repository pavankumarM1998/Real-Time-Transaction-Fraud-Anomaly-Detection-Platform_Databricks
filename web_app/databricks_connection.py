"""Everything the web page asks Databricks: send payments, run queries and ask the model."""
import io
import os
import sys
from functools import lru_cache

from databricks.sdk import WorkspaceClient
from databricks.sdk.core import Config
from databricks.sdk.service.sql import StatementParameterListItem, StatementState

from payments import SCENARIOS, make_file_name, make_scenario, to_csv

CATALOG = os.getenv("FRAUD_CATALOG", "fraud_detection")
INCOMING_FOLDER = f"/Volumes/{CATALOG}/bronze/incoming"
MODEL_ENDPOINT = f"{CATALOG}_model"


@lru_cache
def get_client(wait_seconds=60):
    """Sign in once, with the Databricks CLI profile created by `databricks auth login`."""
    profile = os.getenv("DATABRICKS_CONFIG_PROFILE", "fraud")
    # The short retry limit stops the page hanging when Databricks cannot be reached
    return WorkspaceClient(config=Config(profile=profile, http_timeout_seconds=wait_seconds, retry_timeout_seconds=5))


@lru_cache(maxsize=1)
def get_warehouse_id():
    """Use the warehouse that comes with the workspace."""
    return next(iter(get_client().warehouses.list())).id


def send_payments(payments):
    """Save the payments as one CSV file in the incoming folder. Returns the file name."""
    file_name = make_file_name()
    content = io.BytesIO(to_csv(payments).encode("utf-8"))
    get_client().files.upload(f"{INCOMING_FOLDER}/{file_name}", content, overwrite=False)
    return file_name


def run_sql(query, **values):
    """Run a query and return its rows. Each value fills the place with the same name in the query, such as :name."""
    answer = get_client().statement_execution.execute_statement(
        warehouse_id=get_warehouse_id(),
        statement=query,
        parameters=[StatementParameterListItem(name=name, value=value) for name, value in values.items()],
        wait_timeout="25s",
    )
    if answer.status.state in (StatementState.PENDING, StatementState.RUNNING):
        raise TimeoutError("The SQL warehouse is still starting")
    if answer.status.state != StatementState.SUCCEEDED:
        raise RuntimeError(answer.status.error.message)

    columns = [column.name for column in answer.manifest.schema.columns or []]
    rows = (answer.result.data_array if answer.result else None) or []
    return [dict(zip(columns, row)) for row in rows]


def ask_model(payments, wait_seconds=6):
    """Ask the online model for the fraud probability of each payment. Returns None if it does not answer in time."""
    try:
        endpoints = get_client(wait_seconds).serving_endpoints
        answer = endpoints.query(name=MODEL_ENDPOINT, dataframe_records=payments)
        return [probability[1] for probability in answer.predictions]
    except Exception as error:
        print("The model did not answer, using the rules only:", error)
        return None


def get_decisions(file_name):
    """Return what the live job decided for each payment of one file."""
    rows = run_sql(
        f"""
        SELECT transaction_id, decision, CAST(ROUND(fraud_score, 1) AS STRING) AS score, rule_reasons AS reasons
        FROM {CATALOG}.gold.fraud_transaction_decisions
        WHERE source_file = :file_name
        UNION ALL
        SELECT transaction_id, 'QUARANTINE', NULL, error_code
        FROM {CATALOG}.silver.transactions_quarantine
        WHERE source_file = :file_name
        """,
        file_name=file_name,
    )
    return {row["transaction_id"]: row for row in rows}


if __name__ == "__main__":
    # Send a test without the web page, for example: python databricks_connection.py burst
    scenario = sys.argv[1] if len(sys.argv) > 1 else "normal"
    if scenario not in SCENARIOS:
        sys.exit(f"Choose one of: {', '.join(SCENARIOS)}")
    print("Sent", send_payments(make_scenario(scenario)))
