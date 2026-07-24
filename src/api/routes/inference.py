"""Inference API routes."""

from __future__ import annotations

import hashlib
import json
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from slidex.config import get_settings, ISA
from slidex.models import ModelRegistry
from slidex.features import FeatureCache

router = APIRouter()


class PredictionRequest(BaseModel):
    """Prediction request."""
    isa: str = Field(..., description="ISA type")
    features: dict[str, float] = Field(..., description="Feature values")
    model_version: Optional[int] = Field(None, description="Specific model version")


class PredictionResponse(BaseModel):
    """Prediction response."""
    isa: str
    model_version: int
    predictions: dict[str, float]
    cached: bool = False


class BatchPredictionRequest(BaseModel):
    """Batch prediction request."""
    isa: str
    samples: list[dict[str, float]]
    model_version: Optional[int] = None


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""
    isa: str
    model_version: int
    predictions: list[dict[str, float]]
    sample_count: int


@router.post("/single")
async def predict_single(request: PredictionRequest) -> PredictionResponse:
    """Make a single prediction."""
    settings = get_settings()
    registry = ModelRegistry(settings)
    cache = FeatureCache(settings)

    try:
        isa_enum = ISA(request.isa.lower())
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid ISA: {request.isa}")

    # Check cache
    feature_hash = hashlib.md5(
        json.dumps(request.features, sort_keys=True).encode()
    ).hexdigest()

    cached_prediction = cache.get_prediction(isa_enum, feature_hash)
    if cached_prediction:
        return PredictionResponse(
            isa=request.isa,
            model_version=cached_prediction.get("model_version", 0),
            predictions=cached_prediction.get("predictions", {}),
            cached=True,
        )

    # Load model
    try:
        model = registry.load_model(isa_enum, version=request.model_version)
        version = request.model_version or registry.get_production_version(isa_enum) or 0
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Model not found: {e}")

    # Make prediction
    import pandas as pd

    features_df = pd.DataFrame([request.features])
    predictions = model.predict(features_df)

    if predictions.ndim == 1:
        predictions = predictions.reshape(1, -1)

    # Assume single target (clock_cycles) for now
    result = {"clock_cycles": float(predictions[0, 0])}

    # Cache result
    cache.set_prediction(
        isa_enum,
        feature_hash,
        {"model_version": version, "predictions": result},
    )

    return PredictionResponse(
        isa=request.isa,
        model_version=version,
        predictions=result,
        cached=False,
    )


@router.post("/batch")
async def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Make batch predictions."""
    settings = get_settings()
    registry = ModelRegistry(settings)

    try:
        isa_enum = ISA(request.isa.lower())
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid ISA: {request.isa}")

    # Load model
    try:
        model = registry.load_model(isa_enum, version=request.model_version)
        version = request.model_version or registry.get_production_version(isa_enum) or 0
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Model not found: {e}")

    # Make predictions
    import pandas as pd

    features_df = pd.DataFrame(request.samples)
    predictions = model.predict(features_df)

    if predictions.ndim == 1:
        predictions = predictions.reshape(-1, 1)

    # Format results
    results = []
    for i in range(len(predictions)):
        results.append({"clock_cycles": float(predictions[i, 0])})

    return BatchPredictionResponse(
        isa=request.isa,
        model_version=version,
        predictions=results,
        sample_count=len(results),
    )


@router.get("/cache/stats")
async def get_cache_stats() -> dict:
    """Get cache statistics."""
    settings = get_settings()
    cache = FeatureCache(settings)
    return cache.get_stats()


@router.delete("/cache/{isa}")
async def invalidate_cache(isa: str) -> dict:
    """Invalidate cache for an ISA."""
    settings = get_settings()
    cache = FeatureCache(settings)

    try:
        isa_enum = ISA(isa.lower())
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid ISA: {isa}")

    deleted = cache.invalidate_isa(isa_enum)
    return {"isa": isa, "keys_deleted": deleted}
