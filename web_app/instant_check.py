"""Decides about payments within seconds, while the live job does the full check later."""
import json
import time

from databricks_connection import CATALOG, ask_model, run_sql

# The same numbers, in the same order, as in notebooks/03_train_model.py
FEATURES = ["amount", "amount_vs_customer_avg", "velocity_5m", "velocity_30m", "fraud_rate", "chargeback_rate"]

PAYMENT_COLUMNS = (
    "transaction_id STRING, customer_id STRING, merchant_id STRING, transaction_timestamp TIMESTAMP, "
    "amount DOUBLE, transaction_status STRING, country_code STRING"
)

# The same velocity as in notebooks/07_score.py. The last payments of the customer come from silver,
# and from the earlier instant checks, because the live job may not have seen those yet.
DETAILS_QUERY = f"""
    WITH new_payments AS (
        SELECT inline(from_json(:payments, 'ARRAY<STRUCT<{PAYMENT_COLUMNS}>>'))
    ),
    last_payments AS (
        SELECT transaction_id, customer_id, transaction_timestamp, amount, transaction_status FROM new_payments
        UNION
        SELECT transaction_id, customer_id, transaction_timestamp, CAST(amount AS DOUBLE), transaction_status
        FROM {CATALOG}.silver.transactions
        WHERE customer_id = :customer_id AND transaction_timestamp >= current_timestamp() - INTERVAL 1 HOUR
        UNION
        SELECT transaction_id, customer_id, transaction_timestamp, amount, transaction_status
        FROM {CATALOG}.control.instant_decisions
        WHERE customer_id = :customer_id AND transaction_timestamp >= current_timestamp() - INTERVAL 1 HOUR
    ),
    velocity AS (
        SELECT
            transaction_id,
            COUNT(*) OVER last_5_minutes AS payments_5m,
            COUNT(*) OVER last_30_minutes AS payments_30m,
            SUM(amount) OVER last_10_minutes AS total_amount_10m,
            COUNT_IF(transaction_status IN ('FAILED', 'DECLINED')) OVER last_10_minutes AS failed_payments_10m
        FROM last_payments
        WINDOW
            last_5_minutes AS (ORDER BY unix_timestamp(transaction_timestamp) RANGE BETWEEN 300 PRECEDING AND CURRENT ROW),
            last_10_minutes AS (ORDER BY unix_timestamp(transaction_timestamp) RANGE BETWEEN 600 PRECEDING AND CURRENT ROW),
            last_30_minutes AS (ORDER BY unix_timestamp(transaction_timestamp) RANGE BETWEEN 1800 PRECEDING AND CURRENT ROW)
    ),
    details AS (
        SELECT
            p.transaction_id, p.amount, p.country_code, v.* EXCEPT (transaction_id),
            c.home_country, m.merchant_risk_level,
            coalesce(p.amount / nullif(c.avg_transaction_amount, 0), 1) AS amount_vs_customer_avg,
            coalesce(m.fraud_rate, 0) AS fraud_rate,
            coalesce(m.chargeback_rate, 0) AS chargeback_rate
        FROM new_payments p
        JOIN velocity v ON v.transaction_id = p.transaction_id
        LEFT JOIN {CATALOG}.silver.customers c ON c.customer_id = p.customer_id
        LEFT JOIN {CATALOG}.silver.merchants m ON m.merchant_id = p.merchant_id
    )
    SELECT
        transaction_id, amount, amount_vs_customer_avg,
        payments_5m - 1 AS velocity_5m, payments_30m - 1 AS velocity_30m,
        fraud_rate, chargeback_rate,
        least(@points, 100) AS rule_score,
        concat_ws(', ', @reasons) AS rule_reasons
    FROM details
"""

settings = {}


def get_settings():
    """The seven rules and the model's threshold. They live in Databricks, and are read once an hour."""
    if not settings or time.time() - settings["read_at"] > 3600:
        rules = run_sql(f"SELECT reason, points, condition FROM {CATALOG}.control.fraud_rules")
        model = run_sql(f"SELECT decision_threshold FROM {CATALOG}.control.model_status WHERE is_active")
        points = " + ".join(f"CASE WHEN {rule['condition']} THEN {rule['points']} ELSE 0 END" for rule in rules)
        reasons = ", ".join(f"CASE WHEN {rule['condition']} THEN '{rule['reason']}' END" for rule in rules)
        settings["query"] = DETAILS_QUERY.replace("@points", points).replace("@reasons", reasons)
        settings["threshold"] = float(model[0]["decision_threshold"]) if model else 1.0
        settings["read_at"] = time.time()
    return settings


def decide(rule_score, probability, threshold):
    """The same formula and limits as in notebooks/07_score.py and 08_gold.py."""
    score = rule_score if probability is None else round(probability * 70 + rule_score * 0.30, 2)
    suspected = rule_score >= 80 or (probability is not None and probability >= threshold)
    if score >= 60:
        return "BLOCK", score
    if score >= 30 or suspected:
        return "REVIEW", score
    return "ALLOW", score


def check_payments(payments):
    """Return the decision for each payment of one customer: transaction_id -> decision, score and reasons."""
    started = time.time()
    answers = {}

    # A payment without a valid amount is refused straight away
    good = []
    for payment in payments:
        if float(payment["amount"]) > 0:
            good.append({**payment, "amount": float(payment["amount"])})
        else:
            answers[payment["transaction_id"]] = {"decision": "QUARANTINE", "score": None, "reasons": "NON_POSITIVE_AMOUNT"}

    if good:
        query, threshold = get_settings()["query"], get_settings()["threshold"]
        rows = run_sql(query, payments=json.dumps(good), customer_id=good[0]["customer_id"])
        probabilities = ask_model([{name: float(row[name]) for name in FEATURES} for row in rows])

        for number, row in enumerate(rows):
            probability = probabilities[number] if probabilities else None
            decision, score = decide(int(row["rule_score"]), probability, threshold)
            answers[row["transaction_id"]] = {
                "decision": decision,
                "score": score,
                "reasons": row["rule_reasons"],
                "scored_by": "model and rules" if probabilities else "rules only",
            }

    return answers, round(time.time() - started, 1)


def save_answers(payments, answers, seconds):
    """Keep the answers in Databricks, so that the next check can count these payments."""
    rows = [
        {**payment, "amount": float(payment["amount"]), **answers[payment["transaction_id"]], "answer_seconds": seconds}
        for payment in payments
        if answers[payment["transaction_id"]]["decision"] != "QUARANTINE"
    ]
    if rows:
        run_sql(
            f"""
            INSERT INTO {CATALOG}.control.instant_decisions
            SELECT transaction_id, customer_id, transaction_timestamp, amount, transaction_status,
                   decision, score, scored_by, answer_seconds, current_timestamp()
            FROM (SELECT inline(from_json(
                :rows,
                'ARRAY<STRUCT<{PAYMENT_COLUMNS}, decision STRING, score DOUBLE, scored_by STRING, answer_seconds DOUBLE>>'
            )))
            """,
            rows=json.dumps(rows),
        )
