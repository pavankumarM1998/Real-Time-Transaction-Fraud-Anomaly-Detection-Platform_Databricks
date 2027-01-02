# Real-Time Transaction Fraud & Anomaly Detection on Databricks

An end-to-end project that checks card and UPI payments for fraud. Every payment gets a fraud score, the reasons and a decision: **allow, review or block**. Nobody has to run anything by hand.

Each payment is decided twice:

- **Instant decision, after about 2 seconds.** The web page runs one SQL query and asks the online model.
- **Recorded decision, after about two minutes.** A Databricks job checks the payment fully, saves every step and proves that nothing was lost.

Both use the same rules, the same model and the same formula.

It combines rules that a person can read with a machine learning model. If the model is not available, the rules decide alone, so no payment is left without an answer.

This is a personal portfolio project. All customers, merchants and payments are simulated. Only one separate test uses a public file of real card payments.

**[Step-by-step build guide (PDF)](./Fraud_Detection_Step_by_Step_Guide.pdf)** · **[Guided tour notebook](./notebooks/00_how_it_works.py)** · **[Data dictionary](./docs/data_dictionary.md)**

## Highlights

- **Answers in seconds.** The instant check remembers the last payments of a customer, also the ones the job has not seen yet.
- **Starts by itself.** A Databricks job runs when a payment file arrives.
- **Streams from start to score.** Bronze, silver and the scores read only the payments that are new.
- **Sees bursts.** Every payment is compared with what the same customer did in the last 5, 10 and 30 minutes.
- **Explains itself.** Each decision keeps its score and the rules that matched.
- **Keeps working without the model.** The seven rules take over, and this is tested.
- **Tested on real card payments too.** The same training method was tried on a public file of 284,807 real payments.
- **Reconciled on every run.** 22 checks prove that no payment was lost, counted twice or changed. If one fails, the job fails.
- **Safe to run again.** Any notebook cell can be repeated without an error or double counting.
- **Questions in plain English.** A Genie chat answers from a view with no personal details, and is tested with 20 benchmark questions.

## Architecture

![The web page sends each payment to an instant check, and as a file through bronze, silver, score and gold. Both use the active model from MLflow.](./docs/images/architecture.png)

There are two jobs, both defined in [`databricks.yml`](./databricks.yml).

**`fraud_setup_job`** runs once, and again when you want to train a new model:

| Step | What happens |
|---|---|
| [`01_setup`](./notebooks/01_setup.py) | Creates the schemas, folders and log tables. |
| [`02_reference_data`](./notebooks/02_reference_data.py) | Loads 50,000 customers, 5,000 merchants and 250,000 past payments marked as fraud or not. |
| [`03_train_model`](./notebooks/03_train_model.py) | Trains the model, tests it on unseen payments and saves it with MLflow. Only a model that is good enough becomes active. |
| [`04_first_payments`](./notebooks/04_first_payments.py) | Sends the first 252,000 payments. |
| [`12_instant_check`](./notebooks/12_instant_check.py) | Puts the active model online, so that the web page can ask it. |

**`fraud_live_job`** starts by itself when a payment file arrives:

| Step | What happens |
|---|---|
| [`05_bronze`](./notebooks/05_bronze.py) | Checks each file, rejects bad ones, and saves the raw payments with Auto Loader. |
| [`06_silver`](./notebooks/06_silver.py) | Reads the new payments as a stream and gives the columns their types. Bad payments and duplicates go to quarantine with a reason. |
| [`07_score`](./notebooks/07_score.py) | Reads the good payments as a stream. Works out the velocity, applies the seven rules and asks the model. |
| [`08_gold`](./notebooks/08_gold.py) | Turns the score into a decision, and builds the summaries and the view for the chat. |
| [`09_reconciliation`](./notebooks/09_reconciliation.py) | Compares every step with the one before it. |

The **instant check** is in the web page: [`web_app/instant_check.py`](./web_app/instant_check.py). It reads the rules from a table that `07_score` writes, so both decisions always use the same rules.

Three notebooks are run by hand: [`10_recovery_tests`](./notebooks/10_recovery_tests.py) breaks things on purpose, [`11_monitoring`](./notebooks/11_monitoring.py) shows how the platform is doing, and [`13_real_payments`](./notebooks/13_real_payments.py) tries the training method on real card payments.

**Built with:** PySpark, Spark SQL, Structured Streaming, Auto Loader, Delta Lake, Unity Catalog, MLflow, Model Serving, scikit-learn, Databricks Jobs, Databricks Asset Bundles, Genie and FastAPI.

## How a payment is scored

**1. Seven rules** add points, up to 100:

| Rule | Points |
|---|---|
| Payment of ₹50,000 or more | 20 |
| 5 times the customer's usual amount or more | 25 |
| 5 payments or more in 5 minutes | 20 |
| ₹100,000 or more in 10 minutes | 15 |
| 3 failed or declined payments or more in 10 minutes | 10 |
| High-risk merchant | 10 |
| Payment from outside the customer's home country | 5 |

**2. The model** (logistic regression) gives a fraud probability from six numbers: the amount, how many times the usual amount it is, the customer's other payments in the last 5 and 30 minutes, and the merchant's fraud and chargeback rates.

**3. The final score** is 70% model and 30% rules:

| Score | Decision |
|---|---|
| 60 or more | `BLOCK` |
| 30 to 60, or suspected fraud | `REVIEW` |
| Below 30 | `ALLOW` |

Each payment gets one recorded score, and it is never changed later. A new model is used for new payments only.

### How good is it?

The model learned from the oldest 60% of the past payments. These are the results on the newest 20%, which it had never seen (48,754 normal payments and 1,246 frauds):

| | Blocked | Sent for review | Allowed |
|---|---|---|---|
| Real fraud | 1,240 (99.5%) | 3 | 3 |
| Normal payments | 32 (0.07%) | 73 | 48,649 |

Without the model, the rules alone would block 1 fraud and send 524 (42%) for review. These figures leave out the two 10-minute rules, because the past payments do not have that information.

**These results are better than you would see in real life.** The data is simulated, and its fraud follows clear patterns.

### And on real payments?

Banks hardly ever publish real payments. One well-known public file has [real card payments](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), with customers and merchants hidden. The notebook [`13_real_payments`](./notebooks/13_real_payments.py) trains the same kind of model on it, with the same split by time. The newest 20% has 56,962 payments, and 75 of them are fraud:

| Goal: catch at least | Fraud caught | False alarms | Alerts that were right |
|---|---|---|---|
| 95% | 72 of 75 | 12,295 | 1% |
| 90% | 70 of 75 | 6,466 | 1% |
| 80% | 63 of 75 | 90 | 41% |
| 70% | 50 of 75 | 3 | 94% |

The method works on real payments, but the numbers are clearly lower. Catching nearly all fraud would disturb thousands of normal customers, so a bank has to choose a goal in between. This test is about the training method only. The seven rules and the velocity cannot be tested on this file, because it does not show who paid.

### A lesson from the first version

An earlier version of this project calculated velocity from the dates of the past payments. Those payments are spread over nine months, so the result was always 1 and the model could not learn what a burst looks like. Using the velocity that is recorded with the past payments fixed this. On the same unseen payments, the share of alerts that were really fraud rose from 54% to 100%, at the same 97% of fraud caught.

## Data quality

| Problem | What happens |
|---|---|
| A file with a wrong name, wrong columns or no payments | The file is rejected, and the reason is logged. |
| A file name that was already received | The file is rejected. |
| A payment without an ID, with an invalid date or amount, in another currency, or with an unknown customer or merchant | It goes to quarantine with a reason. The other payments in the file continue. |
| A customer or merchant without a name, or with an impossible risk level, amount or rate | It goes to its own quarantine table with a reason. |
| A customer, merchant or training file with a missing column or an unreadable number | The load stops with a clear error. |
| The same payment sent twice | It counts once. The second copy goes to quarantine. |
| The model cannot be loaded | The rules decide alone, and the payment is marked `rules only`. |

Reconciliation then compares the files, bronze, silver, scores, gold, the summaries and the chat view. It compares totals, and also payment by payment, because equal totals can hide two opposite mistakes.

### Test results

| Test | Result |
|---|---|
| Eight payments in two minutes, sent from the web page | 5 allowed, 1 sent for review, 2 blocked. Instant decision after 1.5 s, recorded decision on the page after 1 min 49 s |
| One more normal payment by the same customer, 5 seconds later | Blocked at once, because the instant check remembers the burst |
| Instant and recorded decisions compared | The same for all 22 payments in two rounds of tests |
| Every code cell run twice in a row | No errors, and the same numbers |
| The same payments sent in a second file | Counted once, and the copy is in quarantine |
| A file without a column, with a wrong name, or with a name used before | Rejected, each with its reason |
| The model switched off | The rules decided alone |
| A step that stopped before it saved everything | The next run repaired it, and nothing was counted twice |
| The whole silver table deleted | The next run built it again from bronze, and no score changed |
| Eight bad customers and merchants in the reference files | All in quarantine, each with its reason |
| One payment deleted from gold | Caught by 8 checks |
| ₹10 moved between two payments, so the total stayed equal | Caught by the payment-by-payment checks |
| One `BLOCK` changed to `ALLOW` | Caught |
| One score changed | Caught |
| One payment deleted from bronze | Caught by 3 checks |

## Try it: send a payment

![Web page with ready-made tests and a form to make your own payment](./docs/images/web-page.png)

The web page has five ready-made tests. This is the result of **Burst of payments**. The first payments are allowed. As the burst grows, the score rises and the last payments are blocked. The instant decision is there at once, and the recorded one follows:

![Eight payments in two minutes: five allowed, one sent for review, two blocked. Instant and recorded decisions are the same.](./docs/images/decision.png)

## Chat with the data

The chat is a [Genie space](./genie/ask_about_fraud.geniespace.json) inside Databricks. It writes SQL for each question, runs it on `gold.payments_chat`, and shows the SQL it used. Try:

- How many payments were blocked today?
- Why were payments blocked?
- Show blocked payments by type of shop as a chart

The latest benchmark run marked 20 of 20 answers correct. Genie can write its SQL differently each time, so check the SQL before you rely on an answer.

## Run it yourself

To learn by building it click by click, follow the [PDF guide](./Fraud_Detection_Step_by_Step_Guide.pdf). To deploy the finished project, use the steps below.

You need a Databricks workspace with Unity Catalog (Free Edition works), Python 3.11 or later, and the [Databricks CLI](https://docs.databricks.com/aws/en/dev-tools/cli/install). The commands are for PowerShell on Windows.

**1. Get the code and sign in.** The last command opens your browser.

```powershell
git clone https://github.com/pavankumarM1998/Real-Time-Transaction-Fraud-Anomaly-Detection-Platform_Databricks.git
cd Real-Time-Transaction-Fraud-Anomaly-Detection-Platform_Databricks
databricks auth login --host https://<your-workspace>.cloud.databricks.com --profile fraud
```

**2. Create the catalog** in the Databricks SQL editor.

```sql
CREATE CATALOG IF NOT EXISTS fraud_detection;
```

**3. Deploy the folder for payment files, then the two jobs.**

```powershell
databricks bundle deploy --profile fraud --select schemas.bronze,volumes.incoming
databricks bundle deploy --profile fraud --select jobs.fraud_setup_job,jobs.fraud_live_job
```

If the second command says "No volume is defined", wait about five minutes and run it again. Databricks needs time to notice a new volume.

**4. Run the setup.** The first time, it takes a few minutes longer than later runs, because Databricks prepares a small server for the online model. The setup also sends the first payments, and the live job then starts by itself.

```powershell
databricks bundle run fraud_setup_job --profile fraud
```

**5. Add the chat.** Wait until `fraud_live_job` has finished once, because the chat needs a view that it creates. After a later change to the project, only this command is needed.

```powershell
databricks bundle deploy --profile fraud
```

**6. Start the web page**, then open `http://localhost:8000`.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r web_app\requirements.txt
cd web_app
..\.venv\Scripts\python -m uvicorn app:app --port 8000
```

Wait until the page says **Instant check: ready**. Databricks switches the online model off when nobody uses it, and waking it up can take a minute.

To send a test without the web page, run `..\.venv\Scripts\python databricks_connection.py burst`.

## Project structure

```text
├── notebooks/        Guided tour (00), setup job (01 to 04 and 12), live job (05 to 09), tests and monitoring (10, 11),
│                     real card payments (13)
├── data/             Customers, merchants, labelled past payments and the first payments (simulated, compressed CSV)
├── web_app/          Web page to send test payments, with the instant check
├── genie/            Chat instructions, example queries and benchmarks
├── docs/             Data dictionary and images
├── databricks.yml    Both jobs, the trigger and the chat, deployed as code
└── Fraud_Detection_Step_by_Step_Guide.pdf
```

## Known limits

- **Seconds, not milliseconds.** In the tests, the instant decision took 1.5 to 2.4 seconds, and most of that was the SQL query. Banks answer faster, with databases that are made for this and always on. The first answer after a break is slower, because Databricks switches off what nobody uses.
- **The instant check does less.** It looks only at the amount before it decides. The live job does all the payment checks, and its decision is the one that counts.
- **The payments are simulated.** The test on real payments covers the training method, and not the whole platform.
- **The rules have little weight next to the model.** A payment from abroad adds only 5 points, and the rules count for 30% of the score. This is a choice, and it can be changed in one place in `07_score`.
- **Late payments.** A payment counts the earlier payments that have arrived by then. If one arrives late, older scores are not changed.
- **Gold is rebuilt on each run.** This keeps the code simple at this size. With many millions of payments, it should process only new data, as silver and the scores already do.
- **Almost all payments are from one day**, 1 September 2026, so the data cannot show trends over time.
- **Databricks Free Edition** has a daily compute quota and allows only a limited number of online models. A step sometimes has to wait for a free machine. In one test this took five minutes. A step that hangs for 10 minutes is stopped and tried again.
