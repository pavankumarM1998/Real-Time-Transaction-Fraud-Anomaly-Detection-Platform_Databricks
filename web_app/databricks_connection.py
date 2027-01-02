"""Sends payment files to Databricks and reads the decisions."""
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


@lru_cache(maxsize=1)
def get_client():
    """Sign in once, with the Databricks CLI profile created by `databricks auth login`."""
    profile = os.getenv("DATABRICKS_CONFIG_PROFILE", "fraud")
    # The short retry limit stops the page hanging when Databricks cannot be reached
    return WorkspaceClient(config=Config(profile=profile, retry_timeout_seconds=5))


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


def get_decisions(file_name):
    """Return what Databricks decided for each payment of one file, or None while the warehouse starts."""
    answer = get_client().statement_execution.execute_statement(
        warehouse_id=get_warehouse_id(),
        statement=f"""
            SELECT transaction_id, decision, CAST(ROUND(fraud_score, 1) AS STRING), risk_level, rule_reasons
            FROM {CATALOG}.gold.fraud_transaction_decisions
            WHERE source_file = :file_name
            UNION ALL
            SELECT transaction_id, 'QUARANTINE', NULL, NULL, error_code
            FROM {CATALOG}.silver.transactions_quarantine
            WHERE source_file = :file_name
        """,
        parameters=[StatementParameterListItem(name="file_name", value=file_name)],
        wait_timeout="15s",
    )
    if answer.status.state in (StatementState.PENDING, StatementState.RUNNING):
        return None
    if answer.status.state != StatementState.SUCCEEDED:
        raise RuntimeError(answer.status.error.message)

    rows = answer.result.data_array or []
    return {row[0]: {"decision": row[1], "score": row[2], "risk": row[3], "reasons": row[4]} for row in rows}


if __name__ == "__main__":
    # Send a test without the web page, for example: python databricks_connection.py burst
    scenario = sys.argv[1] if len(sys.argv) > 1 else "normal"
    if scenario not in SCENARIOS:
        sys.exit(f"Choose one of: {', '.join(SCENARIOS)}")
    print("Sent", send_payments(make_scenario(scenario)))
