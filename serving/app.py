from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.predictor import FraudPredictor


class TransactionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: datetime
    amount: float = Field(..., gt=0)
    currency: str
    account_age_days: float = Field(..., ge=0)
    failed_attempts_1h: float = Field(..., ge=0)
    distance_from_home_km: Optional[float] = Field(default=None, ge=0)
    kyc_verified: int = Field(..., ge=0, le=1)
    is_new_device: int = Field(..., ge=0, le=1)
    is_vpn_or_proxy: int = Field(..., ge=0, le=1)
    is_international: int = Field(..., ge=0, le=1)
    merchant_category: str
    payment_method: str
    entry_mode: str
    user_home_country: str
    device_type: str
    ip_country: Optional[str] = None

    time_since_last_tx_sec: Optional[float] = Field(default=None, ge=0)
    amount_to_user_avg_ratio: Optional[float] = Field(default=None, ge=0)


class PredictResponse(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str] = None


def get_predictor(app: FastAPI) -> FraudPredictor:
    predictor = getattr(app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return predictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = FraudPredictor()
    yield
    app.state.predictor = None


app = FastAPI(title="PayFlow Fraud Detection API", version="1.0.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    predictor = getattr(app.state, "predictor", None)
    return HealthResponse(
        status="ok",
        model_loaded=predictor is not None,
        model_version=None if predictor is None else predictor.model_version,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: TransactionRequest) -> PredictResponse:
    predictor = get_predictor(app)
    try:
        result = predictor.predict(request.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PredictResponse(
        fraud_probability=round(result.fraud_probability, 6),
        is_fraud=result.is_fraud,
        threshold=result.threshold,
        model_version=result.model_version,
    )
