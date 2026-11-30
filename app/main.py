"""PredictIQ FastAPI application.

Run with: uvicorn app.main:app --reload
Docs available at /docs once running.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException

from app.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerRecord,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from src.predict import LoadedModel, ModelNotAvailableError, load_model, predict_one

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("predictiq.api")

app = FastAPI(
    title="PredictIQ",
    description="Customer churn prediction API built on a trained scikit-learn pipeline.",
    version="1.0.0",
)

_state: dict[str, LoadedModel | None] = {"model": None}


@app.on_event("startup")
def startup_load_model() -> None:
    """Load the saved model pipeline once at startup (never retrains)."""
    try:
        _state["model"] = load_model()
        logger.info("Model loaded: %s", _state["model"].metadata.get("selected_model"))
    except ModelNotAvailableError as exc:
        _state["model"] = None
        logger.warning("Model not available at startup: %s", exc)


def _get_loaded_model() -> LoadedModel:
    model = _state.get("model")
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not available. Train it first by running train.py.",
        )
    return model


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    model = _state.get("model")
    return HealthResponse(
        status="ok",
        model_loaded=model is not None,
        selected_model=model.metadata.get("selected_model") if model else None,
    )


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    model = _get_loaded_model()
    meta = model.metadata
    return ModelInfoResponse(
        selected_model=meta["selected_model"],
        selection_metric=meta["selection_metric"],
        metrics=meta["metrics"],
        best_params=meta["best_params"],
        train_size=meta["train_size"],
        test_size=meta["test_size"],
        features=meta["features"],
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(record: CustomerRecord) -> PredictionResponse:
    model = _get_loaded_model()
    try:
        result = predict_one(model, record.model_dump())
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc
    return PredictionResponse(**result)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    if not request.records:
        raise HTTPException(status_code=400, detail="records must contain at least one item.")

    model = _get_loaded_model()
    try:
        predictions = [
            PredictionResponse(**predict_one(model, record.model_dump()))
            for record in request.records
        ]
    except Exception as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=400, detail=f"Batch prediction failed: {exc}") from exc
    return BatchPredictionResponse(predictions=predictions)
