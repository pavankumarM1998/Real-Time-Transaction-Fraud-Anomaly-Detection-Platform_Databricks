# Data dictionary

Everything is in the catalog `fraud_detection`. All times are in UTC and all amounts are in Indian rupees. All data is simulated.

## Where the files are

| Volume | What it holds |
|---|---|
| `bronze.incoming` | New payment files. The live job watches this folder. |
| `bronze.files` | Files that were already looked at, in the folders `accepted`, `rejected` and `reference` |
| `bronze.checkpoints` | The notes of the three streams: which files and payments they have read |

A payment file is a CSV file named `transactions_<yyyymmdd>_<hhmmss>_<number>.csv`, with these 14 columns in this order:

| Column | Example | Rule |
|---|---|---|
| `transaction_id` | `LIVE81D8F1DA0F5F` | Required, and used only once |
| `customer_id` | `CUST000029` | Required, and must be a known customer |
| `merchant_id` | `MER00015` | Required, and must be a known merchant |
| `transaction_timestamp` | `2027-01-02 06:20:33` | A valid date and time |
| `amount` | `965.62` | A number above 0 |
| `currency_code` | `INR` | Only INR |
| `payment_method` | `WALLET` | UPI, CREDIT_CARD, DEBIT_CARD, NET_BANKING or WALLET (not checked) |
| `merchant_category` | `GROCERY` | Not checked |
| `transaction_status` | `SUCCESS` | SUCCESS, FAILED, DECLINED or PENDING |
| `device_id`, `ip_address`, `latitude`, `longitude` | | Not checked, and not used for the score |
| `country_code` | `IN` | Compared with the customer's home country |

## Tables

| Table or view | One row is | What it holds |
|---|---|---|
| `bronze.transactions` | a payment as it arrived | The 14 columns as text, with `payment_source` (`initial` or `live`), `source_file` and `loaded_at` |
| `bronze.customers`, `bronze.merchants`, `bronze.fraud_labels` | a line of the file | The reference files as text |
| `silver.customers` | a customer | Usual payment amount, monthly spend, home city, state and country, risk level |
| `silver.merchants` | a merchant | Category, risk level, fraud rate and chargeback rate |
| `silver.customers_quarantine`, `silver.merchants_quarantine` | a bad customer or merchant | The same columns and the `error_code` |
| `silver.fraud_labels` | a past payment | What the model learns from. `is_fraud` is 1 or 0. |
| `silver.transactions` | a good payment | Clean columns with the correct types |
| `silver.transactions_quarantine` | a bad payment | The original text and the `error_code` |
| `silver.transaction_scores` | a scored payment | Velocity, rule points, model probability and final score |
| `gold.fraud_transaction_decisions` | a payment | The decision and everything that explains it |
| `gold.customer_fraud_summary` | a customer | Payments and amounts: total, blocked, for review and suspected fraud. Average and highest score, highest risk level and last payment. |
| `gold.merchant_fraud_summary` | a merchant | The same as for customers, with the merchant's category and without the last payment |
| `gold.payments_chat` (view) | a payment | For the chat, without customer names, devices or IP addresses |
| `control.file_log` | a file received | Accepted or rejected, and why |
| `control.model_status` | a model version | Test results, threshold, and which version is active |
| `control.reconciliation_results` | a check in a run | Expected and actual value, PASS or FAIL |
| `control.fraud_rules` | a fraud rule | Reason, points and condition. `07_score` writes it, and the instant check reads it. |
| `control.instant_decisions` | an answer of the instant check | Decision, score and how many seconds it took. Bad payments are not saved here. |
| `ml.fraud_detection_model` (model) | | Every version of the fraud model |
| `fraud_detection_model` (serving endpoint) | | The active version, online for the instant check |

## Columns that explain a decision

| Column | Meaning |
|---|---|
| `amount_vs_customer_avg` | How many times the customer's usual amount. 1 is usual. |
| `payments_5m`, `payments_10m`, `payments_30m` | Payments by the customer in the last 5, 10 and 30 minutes, this one included. `payments_30m` is only in `silver.transaction_scores`. |
| `total_amount_10m` | Total amount by the customer in the last 10 minutes, this one included |
| `failed_payments_10m` | FAILED or DECLINED payments in the last 10 minutes |
| `rule_score`, `rule_reasons` | Points from the seven rules (0 to 100), and the rules that matched |
| `fraud_probability` | From the model, 0 to 1. Empty if the model was not available. |
| `fraud_score` | 70% model and 30% rules, 0 to 100 |
| `risk_level` | CRITICAL (80 or more), HIGH (60), MEDIUM (30) or LOW |
| `is_suspected_fraud` | The probability reached the model's threshold, or the rules gave 80 points or more |
| `decision` | BLOCK, REVIEW or ALLOW |
| `scored_by`, `model_version` | `model and rules` with the version used, or `rules only` |

## Quarantine reasons

`MISSING_TRANSACTION_ID`, `MISSING_CUSTOMER_ID`, `MISSING_MERCHANT_ID`, `INVALID_TRANSACTION_TIMESTAMP`, `INVALID_AMOUNT`, `NON_POSITIVE_AMOUNT`, `INVALID_TRANSACTION_STATUS`, `UNSUPPORTED_CURRENCY`, `UNKNOWN_CUSTOMER`, `UNKNOWN_MERCHANT`, `DUPLICATE_TRANSACTION`

For customers and merchants: `MISSING_CUSTOMER_ID`, `MISSING_CUSTOMER_NAME`, `MISSING_MERCHANT_ID`, `MISSING_MERCHANT_NAME`, `MISSING_CATEGORY`, `INVALID_RISK_LEVEL`, `NEGATIVE_AMOUNT`, `INVALID_RATE`. A payment of a quarantined customer or merchant gets `UNKNOWN_CUSTOMER` or `UNKNOWN_MERCHANT`.

## Reasons for rejecting a file

`WRONG_FILE_NAME`, `FILE_ALREADY_RECEIVED`, `WRONG_COLUMNS`, `NO_PAYMENTS`
