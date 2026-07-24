"""Data management API routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from slidex.config import get_settings, ISA
from slidex.data.loaders import PostgresLoader

router = APIRouter()


class SplitInfo(BaseModel):
    """Data split information."""
    id: int
    isa: str
    version: str
    split_type: str
    minio_path: str
    row_count: int
    column_count: int
    created_at: str


class IngestionRunInfo(BaseModel):
    """Ingestion run information."""
    id: int
    isa: str
    source_path: str
    minio_path: str
    file_count: int
    total_rows: int
    ingested_at: str


@router.get("/splits")
async def list_splits(
    isa: Optional[str] = Query(None, description="Filter by ISA"),
    version: Optional[str] = Query(None, description="Filter by version"),
) -> list[SplitInfo]:
    """List data splits."""
    settings = get_settings()
    postgres = PostgresLoader(settings)

    query = "SELECT * FROM data.splits WHERE 1=1"
    params = []

    if isa:
        query += " AND isa = %s"
        params.append(isa.lower())
    if version:
        query += " AND version = %s"
        params.append(version)

    query += " ORDER BY created_at DESC"

    with postgres.cursor() as cur:
        cur.execute(query, params)
        rows = cur.fetchall()

    return [
        SplitInfo(
            id=r["id"],
            isa=r["isa"],
            version=r["version"],
            split_type=r["split_type"],
            minio_path=r["minio_path"],
            row_count=r["row_count"],
            column_count=r["column_count"],
            created_at=r["created_at"].isoformat(),
        )
        for r in rows
    ]


@router.get("/splits/{isa}/latest")
async def get_latest_split(isa: str) -> SplitInfo:
    """Get the latest split for an ISA."""
    settings = get_settings()
    postgres = PostgresLoader(settings)

    try:
        isa_enum = ISA(isa.lower())
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid ISA: {isa}")

    split = postgres.get_latest_split(isa_enum, "train")

    if not split:
        raise HTTPException(status_code=404, detail=f"No splits found for {isa}")

    return SplitInfo(
        id=split["id"],
        isa=split["isa"],
        version=split["version"],
        split_type=split["split_type"],
        minio_path=split["minio_path"],
        row_count=split["row_count"],
        column_count=split["column_count"],
        created_at=split["created_at"].isoformat(),
    )


@router.get("/ingestion-runs")
async def list_ingestion_runs(
    isa: Optional[str] = Query(None, description="Filter by ISA"),
    limit: int = Query(10, ge=1, le=100),
) -> list[IngestionRunInfo]:
    """List data ingestion runs."""
    settings = get_settings()
    postgres = PostgresLoader(settings)

    query = "SELECT * FROM data.ingestion_runs WHERE 1=1"
    params = []

    if isa:
        query += " AND isa = %s"
        params.append(isa.lower())

    query += " ORDER BY ingested_at DESC LIMIT %s"
    params.append(limit)

    with postgres.cursor() as cur:
        cur.execute(query, params)
        rows = cur.fetchall()

    return [
        IngestionRunInfo(
            id=r["id"],
            isa=r["isa"],
            source_path=r["source_path"],
            minio_path=r["minio_path"],
            file_count=r["file_count"],
            total_rows=r["total_rows"],
            ingested_at=r["ingested_at"].isoformat(),
        )
        for r in rows
    ]


@router.get("/ground-truth")
async def list_ground_truth(
    isa: Optional[str] = Query(None, description="Filter by ISA"),
) -> list[dict]:
    """List ground truth datasets."""
    settings = get_settings()
    postgres = PostgresLoader(settings)

    query = "SELECT * FROM data.ground_truth WHERE 1=1"
    params = []

    if isa:
        query += " AND isa = %s"
        params.append(isa.lower())

    query += " ORDER BY created_at DESC"

    with postgres.cursor() as cur:
        cur.execute(query, params)
        rows = cur.fetchall()

    return [
        {
            "id": r["id"],
            "isa": r["isa"],
            "version": r["version"],
            "minio_path": r["minio_path"],
            "row_count": r["row_count"],
            "created_at": r["created_at"].isoformat(),
        }
        for r in rows
    ]
