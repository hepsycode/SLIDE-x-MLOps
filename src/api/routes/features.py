"""Feature management API routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from slidex.config import get_settings, ISA
from slidex.data.loaders import PostgresLoader

router = APIRouter()


class FeatureInfo(BaseModel):
    """Feature information."""
    id: int
    isa: str
    feature_name: str
    category: str
    importance_score: Optional[float]
    selected: bool


@router.get("/registry")
async def list_features(
    isa: Optional[str] = Query(None, description="Filter by ISA"),
    selected_only: bool = Query(False, description="Only show selected features"),
) -> list[FeatureInfo]:
    """List registered features."""
    settings = get_settings()
    postgres = PostgresLoader(settings)

    query = "SELECT * FROM features.registry WHERE 1=1"
    params = []

    if isa:
        query += " AND isa = %s"
        params.append(isa.lower())

    if selected_only:
        query += " AND selected = TRUE"

    query += " ORDER BY importance_score DESC NULLS LAST"

    with postgres.cursor() as cur:
        cur.execute(query, params)
        rows = cur.fetchall()

    return [
        FeatureInfo(
            id=r["id"],
            isa=r["isa"],
            feature_name=r["feature_name"],
            category=r["category"],
            importance_score=r["importance_score"],
            selected=r["selected"],
        )
        for r in rows
    ]


@router.get("/registry/{isa}/selected")
async def get_selected_features(isa: str) -> list[str]:
    """Get selected feature names for an ISA."""
    settings = get_settings()
    postgres = PostgresLoader(settings)

    try:
        ISA(isa.lower())
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid ISA: {isa}")

    with postgres.cursor() as cur:
        cur.execute(
            """
            SELECT feature_name FROM features.registry
            WHERE isa = %s AND selected = TRUE
            ORDER BY importance_score DESC NULLS LAST
            """,
            (isa.lower(),),
        )
        rows = cur.fetchall()

    return [r["feature_name"] for r in rows]


@router.get("/selection-runs")
async def list_selection_runs(
    isa: Optional[str] = Query(None, description="Filter by ISA"),
    limit: int = Query(10, ge=1, le=100),
) -> list[dict]:
    """List feature selection runs."""
    settings = get_settings()
    postgres = PostgresLoader(settings)

    query = "SELECT * FROM features.selection_runs WHERE 1=1"
    params = []

    if isa:
        query += " AND isa = %s"
        params.append(isa.lower())

    query += " ORDER BY created_at DESC LIMIT %s"
    params.append(limit)

    with postgres.cursor() as cur:
        cur.execute(query, params)
        rows = cur.fetchall()

    return [
        {
            "id": r["id"],
            "isa": r["isa"],
            "method": r["method"],
            "selected_features": r["selected_features"],
            "threshold": r["threshold"],
            "created_at": r["created_at"].isoformat(),
        }
        for r in rows
    ]
