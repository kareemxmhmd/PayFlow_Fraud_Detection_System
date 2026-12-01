from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.config import ARTIFACTS_DIR
from src.predict import load_artifacts, predict_transactions


class TransactionInput(BaseModel):

    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "example": {
                "transaction_id": "TX_000001",
                "timestamp": "2026-10-01 14:25:00",
                "user_id": "USR_04153",
                "amount": 154.51,
                "currency": "SAR",
                "merchant_category": "electronics",
                "payment_method": "credit_card",
                "entry_mode": "online_no_3ds",
                "account_age_days": 452.0,
                "user_home_country": "SA",
                "kyc_verified": 0,
                "device_type": "ios",
                "is_new_device": 0,
                "ip_country": "SA",
                "is_vpn_or_proxy": 0,
                "distance_from_home_km": 24.1,
                "failed_attempts_1h": 0,
                "is_international": 0,
            }
        },
    )

    transaction_id: str | None = None
    timestamp: str | None = None
    user_id: str | None = None
    amount: float | None = Field(default=None, ge=0)
    currency: str | None = None
    merchant_category: str | None = None
    payment_method: str | None = None
    entry_mode: str | None = None
    account_age_days: float | None = None
    user_home_country: str | None = None
    kyc_verified: int | None = None
    device_type: str | None = None
    is_new_device: int | None = None
    ip_country: str | None = None
    is_vpn_or_proxy: int | None = None
    distance_from_home_km: float | None = None
    failed_attempts_1h: int | None = None
    is_international: int | None = None


class PredictionOutput(BaseModel):
    transaction_id: str | None = None
    fraud_probability: float
    is_fraud_pred: int
    threshold: float


class BatchPredictionRequest(BaseModel):
    transactions: list[TransactionInput]


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionOutput]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load trained model artifacts once at application startup."""
    try:
        model, metadata = load_artifacts(ARTIFACTS_DIR)
        app.state.model = model
        app.state.threshold = float(metadata["best_threshold"])
    except FileNotFoundError:
        app.state.model = None
        app.state.threshold = None
    yield


app = FastAPI(
    title="PayFlow Fraud Detection API",
    version="1.0.0",
    lifespan=lifespan,
)


def _score_records(records: list[dict[str, Any]]) -> list[PredictionOutput]:
    if app.state.model is None or app.state.threshold is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts not loaded. Run `python -m src.train` first.",
        )

    df = pd.DataFrame(records)
    try:
        results = predict_transactions(
            df,
            model=app.state.model,
            threshold=app.state.threshold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return [PredictionOutput(**row) for row in results.to_dict(orient="records")]


@app.get("/health")
def health() -> dict[str, Any]:
    """Return service health and model readiness."""
    return {
        "status": "ok" if app.state.model is not None else "degraded",
        "model_loaded": app.state.model is not None,
        "threshold": app.state.threshold,
    }


@app.post("/predict", response_model=PredictionOutput)
def predict_one(tx: TransactionInput) -> PredictionOutput:
    """Score a single transaction."""
    return _score_records([tx.model_dump()])[0]


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Score a batch of transactions (supports user history within the batch)."""
    if not payload.transactions:
        return BatchPredictionResponse(predictions=[])
    preds = _score_records([tx.model_dump() for tx in payload.transactions])
    return BatchPredictionResponse(predictions=preds)


if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
