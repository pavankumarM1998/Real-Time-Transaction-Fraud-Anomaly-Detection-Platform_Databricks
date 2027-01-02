"""Web page to send test payments. It shows an instant decision, and later the decision of the live job.

Start it with: python -m uvicorn app:app --port 8000
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from starlette.background import BackgroundTask

from databricks_connection import ask_model, get_decisions, send_payments
from instant_check import FEATURES, check_payments, get_settings, save_answers
from payments import (
    COUNTRIES, CUSTOMERS, MERCHANTS, PAYMENT_METHODS, SCENARIOS, make_payment, make_scenario,
)

app = FastAPI()
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")

# The files sent since the page was started: file name -> payments and instant answers
sent_files = {}


def check_now(payments):
    """The instant check. If it does not work, the page waits for the live job instead."""
    try:
        return check_payments(payments)
    except Exception as error:
        print("The instant check did not work:", error)
        return {}, None


def show_home(request, error=None):
    page = {
        "scenarios": SCENARIOS,
        "customers": CUSTOMERS,
        "merchants": MERCHANTS,
        "methods": PAYMENT_METHODS,
        "countries": COUNTRIES,
        "error": error,
    }
    return templates.TemplateResponse(request, "home.html", page, status_code=502 if error else 200)


def send(request, payments):
    """Check the payments and send them to the live job, both at the same time. Then show the decision."""
    with ThreadPoolExecutor() as two_at_once:
        checking = two_at_once.submit(check_now, payments)
        sending = two_at_once.submit(send_payments, payments)
    answers, seconds = checking.result()

    try:
        file_name = sending.result()
    except Exception as error:
        print("Could not send to Databricks:", error)
        return show_home(request, error="The payment was not sent. Databricks could not be reached, or you are not signed in.")

    sent_files[file_name] = {"payments": payments, "instant": answers, "seconds": seconds}
    # The browser does not have to wait until the answers are saved
    save_later = BackgroundTask(save_answers, payments, answers, seconds) if answers else None
    return RedirectResponse(f"/sent/{file_name}", status_code=303, background=save_later)


@app.get("/")
def home(request: Request):
    return show_home(request)


@app.get("/wake")
def wake():
    """The home page calls this, because Databricks switches off what nobody uses. Waking up can take a minute."""
    try:
        get_settings()
        awake = ask_model([dict.fromkeys(FEATURES, 1.0)], wait_seconds=90) is not None
        ask_model([dict.fromkeys(FEATURES, 1.0)])  # signs in for the real checks, which wait only 6 seconds
    except Exception as error:
        print("Databricks is not ready:", error)
        awake = False
    return {"ready": awake}


@app.post("/scenario/{name}")
def send_scenario(request: Request, name: str):
    if name not in SCENARIOS:
        raise HTTPException(404, "This test does not exist")
    return send(request, make_scenario(name))


@app.post("/payment")
def send_one_payment(
    request: Request,
    customer_id: str = Form(),
    merchant_id: str = Form(),
    amount: float = Form(gt=0, le=10_000_000),
    payment_method: str = Form(),
    country: str = Form(),
):
    customer = next((c for c in CUSTOMERS if c["customer_id"] == customer_id), None)
    merchant = next((m for m in MERCHANTS if m["merchant_id"] == merchant_id), None)
    if not customer or not merchant or payment_method not in PAYMENT_METHODS or country not in COUNTRIES:
        raise HTTPException(422, "Please choose from the lists")
    return send(request, [make_payment(customer, merchant, amount, country=country, method=payment_method)])


@app.get("/sent/{file_name}")
def sent(request: Request, file_name: str):
    if file_name not in sent_files:
        return RedirectResponse("/")
    return templates.TemplateResponse(request, "sent.html", {"file_name": file_name, **sent_files[file_name]})


@app.get("/decisions/{file_name}")
def decisions(file_name: str):
    """The waiting page asks this address every 15 seconds."""
    if file_name not in sent_files:
        raise HTTPException(404, "Unknown file")
    try:
        return {"decisions": get_decisions(file_name)}
    except Exception as error:
        print("Could not read the decisions:", error)
        raise HTTPException(502, "Databricks did not answer")
