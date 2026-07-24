"""Monitoring API routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from slidex.config import get_settings, ISA
from slidex.monitoring import DriftDetector, DataQualityChecker
from slidex.data.loaders import PostgresLoader

router = APIRouter()


class DriftRunInfo(BaseModel):
    """Drift run information."""
    id: int
    isa: str
    reference_version: str
    current_version: str
    drift_share: float
    drifted_columns: int
    total_columns: int
    drift_detected: bool
    should_retrain: bool
    created_at: str


class QualityCheckInfo(BaseModel):
    """Quality check information."""
    id: int
    isa: str
    version: str
    check_type: str
    passed: bool
    created_at: str


@router.get("/drift/history")
async def get_drift_history(
    isa: Optional[str] = Query(None, description="Filter by ISA"),
    limit: int = Query(10, ge=1, le=100),
) -> list[DriftRunInfo]:
    """Get drift detection history."""
    settings = get_settings()
    postgres = PostgresLoader(settings)

    query = "SELECT * FROM monitoring.drift_runs WHERE 1=1"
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
        DriftRunInfo(
            id=r["id"],
            isa=r["isa"],
            reference_version=r["reference_version"],
            current_version=r["current_version"],
            drift_share=r["drift_share"],
            drifted_columns=r["drifted_columns"],
            total_columns=r["total_columns"],
            drift_detected=r["drift_detected"],
            should_retrain=r["should_retrain"],
            created_at=r["created_at"].isoformat(),
        )
        for r in rows
    ]


@router.get("/drift/{isa}/latest")
async def get_latest_drift(isa: str) -> DriftRunInfo:
    """Get latest drift detection for an ISA."""
    settings = get_settings()
    detector = DriftDetector(settings)

    try:
        isa_enum = ISA(isa.lower())
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid ISA: {isa}")

    history = detector.get_drift_history(isa_enum, limit=1)

    if not history:
        raise HTTPException(status_code=404, detail=f"No drift history for {isa}")

    r = history[0]
    return DriftRunInfo(
        id=r["id"],
        isa=r["isa"],
        reference_version=r["reference_version"],
        current_version=r["current_version"],
        drift_share=r["drift_share"],
        drifted_columns=r["drifted_columns"],
        total_columns=r["total_columns"],
        drift_detected=r["drift_detected"],
        should_retrain=r["should_retrain"],
        created_at=r["created_at"].isoformat(),
    )


@router.get("/quality/history")
async def get_quality_history(
    isa: Optional[str] = Query(None, description="Filter by ISA"),
    version: Optional[str] = Query(None, description="Filter by version"),
    limit: int = Query(50, ge=1, le=200),
) -> list[QualityCheckInfo]:
    """Get quality check history."""
    settings = get_settings()
    postgres = PostgresLoader(settings)

    query = "SELECT * FROM monitoring.quality_checks WHERE 1=1"
    params = []

    if isa:
        query += " AND isa = %s"
        params.append(isa.lower())

    if version:
        query += " AND version = %s"
        params.append(version)

    query += " ORDER BY created_at DESC LIMIT %s"
    params.append(limit)

    with postgres.cursor() as cur:
        cur.execute(query, params)
        rows = cur.fetchall()

    return [
        QualityCheckInfo(
            id=r["id"],
            isa=r["isa"],
            version=r["version"],
            check_type=r["check_type"],
            passed=r["passed"],
            created_at=r["created_at"].isoformat(),
        )
        for r in rows
    ]


@router.get("/status")
async def get_monitoring_status() -> dict:
    """Get overall monitoring status."""
    settings = get_settings()
    postgres = PostgresLoader(settings)

    status = {}

    # Get latest drift status per ISA
    with postgres.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT ON (isa) isa, drift_detected, should_retrain, created_at
            FROM monitoring.drift_runs
            ORDER BY isa, created_at DESC
            """
        )
        drift_status = cur.fetchall()

    status["drift"] = {
        r["isa"]: {
            "drift_detected": r["drift_detected"],
            "should_retrain": r["should_retrain"],
            "last_check": r["created_at"].isoformat(),
        }
        for r in drift_status
    }

    # Get latest quality status per ISA
    with postgres.cursor() as cur:
        cur.execute(
            """
            SELECT isa, version, bool_and(passed) as all_passed, max(created_at) as last_check
            FROM monitoring.quality_checks
            GROUP BY isa, version
            ORDER BY last_check DESC
            """
        )
        quality_status = cur.fetchall()

    status["quality"] = {
        f"{r['isa']}_{r['version']}": {
            "all_passed": r["all_passed"],
            "last_check": r["last_check"].isoformat(),
        }
        for r in quality_status[:10]  # Limit to recent
    }

    return status
