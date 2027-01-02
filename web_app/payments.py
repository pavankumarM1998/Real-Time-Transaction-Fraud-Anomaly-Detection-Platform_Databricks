"""Creates the test payments. All customers and merchants are made up."""
import csv
import io
import itertools
import random
import uuid
from datetime import datetime, timedelta, timezone

# The same columns, in the same order, as in notebooks/05_bronze.py
COLUMNS = [
    "transaction_id", "customer_id", "merchant_id", "transaction_timestamp",
    "amount", "currency_code", "payment_method", "merchant_category",
    "transaction_status", "device_id", "ip_address", "latitude", "longitude", "country_code",
]

# A few customers and merchants from data/reference
CUSTOMERS = [
    {"customer_id": "CUST000001", "city": "Chennai", "usual_amount": 1275.24},
    {"customer_id": "CUST000002", "city": "Pune", "usual_amount": 888.48},
    {"customer_id": "CUST000005", "city": "Bengaluru", "usual_amount": 1868.23},
    {"customer_id": "CUST000011", "city": "Kochi", "usual_amount": 1201.51},
    {"customer_id": "CUST000013", "city": "Mysuru", "usual_amount": 1327.85},
    {"customer_id": "CUST000016", "city": "Tirupati", "usual_amount": 963.77},
    {"customer_id": "CUST000029", "city": "Hyderabad", "usual_amount": 1088.21},
    {"customer_id": "CUST000034", "city": "Delhi", "usual_amount": 1808.96},
    {"customer_id": "CUST000039", "city": "Kolkata", "usual_amount": 907.04},
    {"customer_id": "CUST000206", "city": "Mumbai", "usual_amount": 1624.39},
]

MERCHANTS = [
    {"merchant_id": "MER00015", "name": "Value Grocery", "category": "GROCERY"},
    {"merchant_id": "MER00012", "name": "Royal Restaurant", "category": "RESTAURANT"},
    {"merchant_id": "MER00014", "name": "Medi Healthcare", "category": "HEALTHCARE"},
    {"merchant_id": "MER00019", "name": "Tech Electronics", "category": "ELECTRONICS"},
    {"merchant_id": "MER00003", "name": "Sky Travel", "category": "TRAVEL"},
    {"merchant_id": "MER00042", "name": "Gem Jewellery (high risk)", "category": "JEWELLERY"},
]

PAYMENT_METHODS = ["UPI", "CREDIT_CARD", "DEBIT_CARD", "NET_BANKING", "WALLET"]
COUNTRIES = {"IN": "India", "US": "United States", "AE": "United Arab Emirates", "SG": "Singapore"}

SCENARIOS = {
    "normal": {
        "title": "Normal payment",
        "text": "One payment of the customer's usual amount.",
        "expected": "ALLOW",
    },
    "unusual": {
        "title": "Unusual amount",
        "text": "One payment, about five times the usual amount.",
        "expected": "REVIEW",
    },
    "abroad": {
        "title": "Big purchase abroad",
        "text": "One payment of ₹60,000 from the United States.",
        "expected": "BLOCK",
    },
    "burst": {
        "title": "Burst of payments",
        "text": "Eight payments in two minutes, some of them declined.",
        "expected": "ALLOW, then BLOCK",
    },
    "broken": {
        "title": "Broken payment",
        "text": "One payment with a negative amount.",
        "expected": "Quarantine",
    },
}

# Take the customers in turn, so that one test does not affect the next
next_customer = itertools.cycle(random.sample(CUSTOMERS, len(CUSTOMERS)))


def make_payment(customer, merchant, amount, country="IN", status="SUCCESS", method=None, seconds_ago=0):
    """Create one payment. Times are in UTC, like everything in Databricks."""
    paid_at = datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)
    return {
        "transaction_id": f"LIVE{uuid.uuid4().hex[:12].upper()}",
        "customer_id": customer["customer_id"],
        "merchant_id": merchant["merchant_id"],
        "transaction_timestamp": paid_at.strftime("%Y-%m-%d %H:%M:%S"),
        "amount": f"{amount:.2f}",
        "currency_code": "INR",
        "payment_method": method or random.choice(PAYMENT_METHODS),
        "merchant_category": merchant["category"],
        "transaction_status": status,
        "device_id": f"DEV{customer['customer_id'][4:]}1",
        "ip_address": f"10.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(1, 254)}",
        "latitude": "19.076000",
        "longitude": "72.877700",
        "country_code": country,
    }


def make_scenario(name):
    """Create the payments of one ready-made test."""
    customer = next(next_customer)
    merchant = random.choice(MERCHANTS[:5])  # without the high-risk one
    usual = customer["usual_amount"]

    if name == "normal":
        return [make_payment(customer, merchant, usual * random.uniform(0.8, 1.2))]
    if name == "unusual":
        return [make_payment(customer, merchant, usual * 5.1)]
    if name == "abroad":
        return [make_payment(customer, merchant, 60000, country="US")]
    if name == "broken":
        return [make_payment(customer, merchant, -usual)]
    if name == "burst":
        statuses = ["SUCCESS", "DECLINED", "SUCCESS", "DECLINED", "DECLINED", "SUCCESS", "SUCCESS", "SUCCESS"]
        return [
            make_payment(customer, merchant, usual * 1.5, status=status, seconds_ago=15 * (7 - number))
            for number, status in enumerate(statuses)
        ]
    raise ValueError(f"Unknown test: {name}")


def make_file_name():
    """Example: transactions_20270102_101500_042.csv"""
    now = datetime.now(timezone.utc)
    return f"transactions_{now:%Y%m%d_%H%M%S}_{now.microsecond // 1000:03d}.csv"


def to_csv(payments):
    """Turn the payments into the text of a CSV file."""
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(payments)
    return text.getvalue()
