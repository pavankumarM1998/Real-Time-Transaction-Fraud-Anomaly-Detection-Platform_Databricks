"""Checks that the parts of the project fit together. Run with: python -m pytest tests"""
import ast
import csv
import gzip
import io
import json
import re
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT / "web_app"))

import instant_check  # noqa: E402
import payments as web_page  # noqa: E402


def read_notebook(name):
    return (PROJECT / "notebooks" / f"{name}.py").read_text(encoding="utf-8")


def find_value(notebook, variable):
    """Read a simple value, such as a list, from the code of a notebook."""
    for line in ast.walk(ast.parse(read_notebook(notebook))):
        if isinstance(line, ast.Assign) and getattr(line.targets[0], "id", None) == variable:
            return ast.literal_eval(line.value)
    raise AssertionError(f"{variable} is not in {notebook}")


def test_web_page_and_bronze_use_the_same_columns():
    assert web_page.COLUMNS == find_value("05_bronze", "expected_columns")


def test_bronze_accepts_the_file_names():
    name_rule = find_value("05_bronze", "name_rule")
    assert re.fullmatch(name_rule, web_page.make_file_name())
    assert re.fullmatch(name_rule, find_value("04_first_payments", "file_name"))
    assert not re.fullmatch(name_rule, "payments.csv")


def test_training_and_scoring_use_the_same_numbers_in_the_same_order():
    assert find_value("03_train_model", "features") == find_value("07_score", "features")


def test_instant_check_uses_the_same_numbers_as_the_model():
    assert instant_check.FEATURES == find_value("03_train_model", "features")


@pytest.mark.parametrize("rule_score, probability, expected", [
    (0, 0.0, ("ALLOW", 0.0)),
    (50, 0.5, ("REVIEW", 50.0)),
    (50, 0.9, ("BLOCK", 78.0)),
    (5, 0.35, ("ALLOW", 26.0)),
    (0, 0.4, ("REVIEW", 28.0)),    # below 30, but the model reached its threshold
    (50, None, ("REVIEW", 50)),    # without the model, the rules decide alone
    (60, None, ("BLOCK", 60)),
])
def test_instant_decision(rule_score, probability, expected):
    assert instant_check.decide(rule_score, probability, threshold=0.4) == expected


def test_there_are_seven_rules():
    rules = find_value("07_score", "rules")
    assert [points for _, points, _ in rules] == [20, 25, 20, 15, 10, 10, 5]


@pytest.mark.parametrize("name", web_page.SCENARIOS)
def test_every_ready_made_test_gives_a_good_file(name):
    payments = web_page.make_scenario(name)
    rows = list(csv.DictReader(io.StringIO(web_page.to_csv(payments))))
    assert len(rows) == (8 if name == "burst" else 1)
    assert list(rows[0]) == web_page.COLUMNS
    assert len({row["transaction_id"] for row in rows}) == len(rows)
    assert (float(rows[0]["amount"]) < 0) == (name == "broken")


def test_reference_files_have_the_columns_we_need():
    for table, needed in find_value("02_reference_data", "needed_columns").items():
        path = next((PROJECT / "data/reference").glob(f"{table}_*.csv.gz"))
        with gzip.open(path, "rt", encoding="utf-8") as file:
            assert set(needed) <= set(file.readline().strip().split(","))


def test_web_page_customers_and_merchants_exist():
    for table, known in (("customers", web_page.CUSTOMERS), ("merchants", web_page.MERCHANTS)):
        path = next((PROJECT / "data/reference").glob(f"{table}_*.csv.gz"))
        with gzip.open(path, "rt", encoding="utf-8") as file:
            ids = {line.split(",")[0] for line in file}
        assert {row[f"{table[:-1]}_id"] for row in known} <= ids


def test_chat_has_20_benchmarks_and_reads_one_view():
    chat = json.loads((PROJECT / "genie/ask_about_fraud.geniespace.json").read_text(encoding="utf-8"))
    assert len(chat["benchmarks"]["questions"]) == 20
    assert [table["identifier"] for table in chat["data_sources"]["tables"]] == ["fraud_detection.gold.payments_chat"]


def test_chat_has_no_personal_details():
    view = read_notebook("08_gold").split("VIEW gold.payments_chat")[1]
    for private in ("customer_name", "date_of_birth", "device_id", "ip_address", "latitude"):
        assert private not in view
