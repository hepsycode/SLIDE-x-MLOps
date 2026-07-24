"""Model management API routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from slidex.config import get_settings, ISA
from slidex.models import ModelRegistry, ModelPromoter

router = APIRouter()


class ModelVersion(BaseModel):
    """Model version information."""
    version: int
    stage: str
    run_id: Optional[str]


class ModelInfo(BaseModel):
    """Model information."""
    name: str
    versions: list[ModelVersion]


class PromotionRequest(BaseModel):
    """Model promotion request."""
    isa: str
    version: Optional[int] = None
    stage: str = "staging"


class PromotionResponse(BaseModel):
    """Model promotion response."""
    isa: str
    model_version: int
    from_stage: str
    to_stage: str
    promoted: bool
    reason: str


@router.get("/list")
async def list_models() -> list[ModelInfo]:
    """List all registered models."""
    settings = get_settings()
    registry = ModelRegistry(settings)

    models = registry.list_models()

    return [
        ModelInfo(
            name=m["name"],
            versions=[
                ModelVersion(
                    version=int(v["version"]),
                    stage=v["stage"],
                    run_id=None,
                )
                for v in m["latest_versions"]
            ],
        )
        for m in models
    ]


@router.get("/{isa}/versions")
async def get_model_versions(isa: str) -> list[dict]:
    """Get all versions for an ISA model."""
    settings = get_settings()
    registry = ModelRegistry(settings)

    try:
        isa_enum = ISA(isa.lower())
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid ISA: {isa}")

    versions = registry.list_versions(isa_enum)
    return versions


@router.get("/{isa}/production")
async def get_production_model(isa: str) -> dict:
    """Get production model info for an ISA."""
    settings = get_settings()
    registry = ModelRegistry(settings)

    try:
        isa_enum = ISA(isa.lower())
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid ISA: {isa}")

    version = registry.get_production_version(isa_enum)

    if version is None:
        raise HTTPException(status_code=404, detail=f"No production model for {isa}")

    metrics = registry.get_model_metrics(isa_enum, version)

    return {
        "isa": isa,
        "version": version,
        "stage": "Production",
        "metrics": metrics,
    }


@router.get("/{isa}/metrics/{version}")
async def get_model_metrics(isa: str, version: int) -> dict:
    """Get metrics for a specific model version."""
    settings = get_settings()
    registry = ModelRegistry(settings)

    try:
        isa_enum = ISA(isa.lower())
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid ISA: {isa}")

    metrics = registry.get_model_metrics(isa_enum, version)

    if not metrics:
        raise HTTPException(status_code=404, detail=f"No metrics found for {isa} v{version}")

    return {
        "isa": isa,
        "version": version,
        "metrics": metrics,
    }


@router.post("/promote")
async def promote_model(request: PromotionRequest) -> PromotionResponse:
    """Promote a model to staging or production."""
    settings = get_settings()
    promoter = ModelPromoter(settings)

    try:
        isa_enum = ISA(request.isa.lower())
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid ISA: {request.isa}")

    if request.stage.lower() == "staging":
        result = promoter.promote_to_staging(isa_enum, version=request.version)
    elif request.stage.lower() == "production":
        result = promoter.promote_to_production(isa_enum, version=request.version)
    else:
        raise HTTPException(status_code=400, detail=f"Invalid stage: {request.stage}")

    return PromotionResponse(
        isa=request.isa,
        model_version=result.model_version,
        from_stage=result.from_stage,
        to_stage=result.to_stage,
        promoted=result.promoted,
        reason=result.reason,
    )


@router.get("/{isa}/compare")
async def compare_models(
    isa: str,
    version1: int = Query(..., description="First version"),
    version2: int = Query(..., description="Second version"),
    metric: str = Query("test_mae", description="Metric to compare"),
) -> dict:
    """Compare two model versions."""
    settings = get_settings()
    registry = ModelRegistry(settings)

    try:
        isa_enum = ISA(isa.lower())
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid ISA: {isa}")

    comparison = registry.compare_versions(isa_enum, version1, version2, metric)
    return comparison
