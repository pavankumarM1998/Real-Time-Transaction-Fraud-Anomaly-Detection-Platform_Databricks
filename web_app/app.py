"""Web page to send test payments and watch the decision come back.

Start it with: python -m uvicorn app:app --port 8000
"""
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates

from databricks_connection import get_decisions, send_payments
from payments import (
    COUNTRIES, CUSTOMERS, MERCHANTS, PAYMENT_METHODS, SCENARIOS, make_payment, make_scenario,
)

app = FastAPI()
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")

# The files sent since the page was started: file name -> payments
sent_files = {}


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
    """Send the payments, then open the page that waits for the decision."""
    try:
        file_name = send_payments(payments)
    except Exception as error:
        print("Could not send to Databricks:", error)
        return show_home(request, error="The payment was not sent. Databricks could not be reached, or you are not signed in.")
    sent_files[file_name] = payments
    return RedirectResponse(f"/sent/{file_name}", status_code=303)


@app.get("/")
def home(request: Request):
    return show_home(request)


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
    return templates.TemplateResponse(
        request, "sent.html", {"file_name": file_name, "payments": sent_files[file_name]}
    )


@app.get("/decisions/{file_name}")
def decisions(file_name: str):
    """The waiting page asks this address every 15 seconds."""
    if file_name not in sent_files:
        raise HTTPException(404, "Unknown file")
    try:
        return {"decisions": get_decisions(file_name) or {}}
    except Exception as error:
        print("Could not read the decisions:", error)
        raise HTTPException(502, "Databricks did not answer")
