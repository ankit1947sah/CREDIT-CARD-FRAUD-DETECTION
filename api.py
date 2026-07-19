from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from predict import predict_transaction


app = FastAPI(title="Credit Card Fraud Detection API", version="1.0.0")


class Transaction(BaseModel):
    amt: float = Field(..., ge=0)
    gender: Literal["M", "F"]
    merchant: str
    category: str
    city: str
    state: str
    zip: int
    dob: str
    trans_date_trans_time: str
    lat: float = 0
    long: float = 0
    merch_lat: float = 0
    merch_long: float = 0
    cc_num: str = "0"
    city_pop: int = 0
    job: str = "unknown"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(transaction: Transaction) -> dict:
    try:
        payload = transaction.model_dump() if hasattr(transaction, "model_dump") else transaction.dict()
        return predict_transaction(payload)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
