"""FastAPI application exposing Telco Churn inference and Prometheus metrics."""

import json
import time
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from telco_churn.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerFeatures,
    HealthResponse,
    PredictionResponse,
)
from telco_churn.config import REPORTS_DIR
from telco_churn.modeling.predict import DEFAULT_MODEL_PATH, load_model, predict_churn

PREDICTION_COUNTER = Counter(
    "telco_churn_predictions_total",
    "Total number of churn predictions served",
    ["outcome"],
)
PREDICTION_LATENCY = Histogram(
    "telco_churn_prediction_latency_seconds",
    "Inference latency in seconds",
)

_STATE: dict[str, Any] = {"model": None}


def get_loaded_model() -> Any:
    """Return cached model or load it from disk on demand."""
    if _STATE["model"] is None and DEFAULT_MODEL_PATH.exists():
        _STATE["model"] = load_model(DEFAULT_MODEL_PATH)
    if _STATE["model"] is None:
        raise HTTPException(status_code=503, detail="Trained model artifact is not available.")
    return _STATE["model"]


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Preload model on application startup if present."""
    if DEFAULT_MODEL_PATH.exists():
        _STATE["model"] = load_model(DEFAULT_MODEL_PATH)
    yield
    _STATE["model"] = None


app = FastAPI(
    title="Telco Customer Churn API",
    description="Production-ready REST and RPC-style ML inference API for churn prediction.",
    version="0.1.0",
    lifespan=lifespan,
)


def _score_customers(records: list[CustomerFeatures]) -> list[PredictionResponse]:
    model = get_loaded_model()
    df = pd.DataFrame([r.model_dump() for r in records])

    start = time.perf_counter()
    raw_preds = predict_churn(model, df)
    PREDICTION_LATENCY.observe(time.perf_counter() - start)

    responses = [PredictionResponse(**item) for item in raw_preds]
    for item in responses:
        PREDICTION_COUNTER.labels(outcome=item.churn_label).inc()
    return responses


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    """Liveness and model readiness check."""
    model_ready = _STATE["model"] is not None or DEFAULT_MODEL_PATH.exists()
    return HealthResponse(status="ok", model_loaded=model_ready)


@app.get("/model-info", tags=["System"])
def model_info() -> dict[str, Any]:
    """Return metadata and evaluation metrics for the active champion model."""
    metrics_path = REPORTS_DIR / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="Model metrics summary not found.")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(customer: CustomerFeatures) -> PredictionResponse:
    """Predict churn risk for a single customer (RESTful endpoint)."""
    return _score_customers([customer])[0]


@app.post("/churn.predict", response_model=PredictionResponse, tags=["Inference"])
def predict_rpc(customer: CustomerFeatures) -> PredictionResponse:
    """Predict churn risk using HTTP RPC-style naming convention."""
    return _score_customers([customer])[0]


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Predict churn risk for a batch of customers."""
    return BatchPredictionResponse(predictions=_score_customers(payload.customers))


@app.get("/metrics", tags=["Monitoring"])
def metrics() -> Response:
    """Expose Prometheus metrics."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
