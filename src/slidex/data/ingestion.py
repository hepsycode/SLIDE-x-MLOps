"""Data ingestion from SLIDE-x simulation results."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from slidex.config import get_settings, ISA
from slidex.data.loaders import MinioLoader, PostgresLoader

logger = logging.getLogger(__name__)

# Mapping from filename patterns to ISA
ISA_PATTERNS = {
    r"(?i)arm(?!v6)": ISA.ARM,
    r"(?i)armv4t": ISA.ARM,
    r"(?i)atmega": ISA.ATMEGA,
    r"(?i)leon3": ISA.LEON3,
    r"(?i)riscv|risc-v": ISA.RISCV,
    r"(?i)thumb|armv6m": ISA.THUMB,
    r"(?i)artix|xc7a": ISA.ARTIX7,
}


class DataIngestion:
    """Handles raw data ingestion from SLIDE-x simulation outputs."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self.minio = MinioLoader(self.settings)
        self.postgres = PostgresLoader(self.settings)

    def detect_isa(self, filename: str) -> Optional[ISA]:
        """Detect ISA from filename."""
        for pattern, isa in ISA_PATTERNS.items():
            if re.search(pattern, filename):
                return isa
        return None

    def find_csv_files(self, source_dir: Path) -> dict[ISA, list[Path]]:
        """Find and categorize CSV files by ISA."""
        files_by_isa: dict[ISA, list[Path]] = {isa: [] for isa in ISA}

        for csv_file in source_dir.rglob("*.csv"):
            isa = self.detect_isa(csv_file.name)
            if isa:
                files_by_isa[isa].append(csv_file)
            else:
                logger.warning(f"Could not detect ISA for: {csv_file.name}")

        return files_by_isa

    def load_csv_safely(self, path: Path) -> Optional[pd.DataFrame]:
        """Load CSV with error handling."""
        try:
            df = pd.read_csv(path)
            df["__source_file"] = path.name
            return df
        except Exception as e:
            logger.error(f"Error loading {path}: {e}")
            return None

    def ingest_from_local(
        self,
        source_dir: Path,
        version: Optional[str] = None,
        upload_to_minio: bool = True,
    ) -> dict[ISA, dict]:
        """Ingest raw data from local directory.

        Args:
            source_dir: Directory containing SLIDE-x CSV outputs
            version: Version tag for this ingestion (auto-generated if None)
            upload_to_minio: Whether to upload to MinIO

        Returns:
            Dictionary with ingestion results per ISA
        """
        version = version or datetime.now().strftime("%Y%m%d_%H%M%S")
        results = {}

        files_by_isa = self.find_csv_files(source_dir)

        for isa, files in files_by_isa.items():
            if not files:
                continue

            logger.info(f"Processing {len(files)} files for {isa.value}")

            # Load and concatenate all files for this ISA
            dfs = []
            for f in files:
                df = self.load_csv_safely(f)
                if df is not None:
                    dfs.append(df)

            if not dfs:
                logger.warning(f"No valid data for {isa.value}")
                continue

            combined = pd.concat(dfs, ignore_index=True)

            # Upload to MinIO
            minio_path = None
            if upload_to_minio:
                minio_path = self.minio.upload_dataframe(
                    df=combined,
                    bucket=self.settings.minio.bucket_raw,
                    path=f"{isa.value}/{version}/raw_data.parquet",
                    format="parquet",
                )

            # Register in PostgreSQL
            self.postgres.cursor(commit=True)
            with self.postgres.cursor(commit=True) as cur:
                cur.execute(
                    """
                    INSERT INTO data.ingestion_runs
                        (isa, source_path, minio_path, file_count, total_rows, metadata)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (
                        isa.value,
                        str(source_dir),
                        minio_path or "",
                        len(files),
                        len(combined),
                        {"version": version, "columns": list(combined.columns)},
                    ),
                )

            results[isa] = {
                "version": version,
                "file_count": len(files),
                "row_count": len(combined),
                "column_count": len(combined.columns),
                "minio_path": minio_path,
                "columns": list(combined.columns),
            }

            logger.info(
                f"Ingested {isa.value}: {len(combined)} rows from {len(files)} files"
            )

        return results

    def ingest_ground_truth(
        self,
        gt_dir: Path,
        version: Optional[str] = None,
    ) -> dict[ISA, dict]:
        """Ingest ground truth files.

        Ground truth files follow naming convention:
        {ISA}_ground_truth.csv
        """
        version = version or datetime.now().strftime("%Y%m%d_%H%M%S")
        results = {}

        for gt_file in gt_dir.glob("*_ground_truth.csv"):
            isa = self.detect_isa(gt_file.stem)
            if not isa:
                logger.warning(f"Could not detect ISA for GT file: {gt_file.name}")
                continue

            df = self.load_csv_safely(gt_file)
            if df is None:
                continue

            # Upload to MinIO
            minio_path = self.minio.upload_dataframe(
                df=df,
                bucket=self.settings.minio.bucket_cleaned,
                path=f"{isa.value}/{version}/ground_truth.parquet",
                format="parquet",
            )

            # Register in PostgreSQL
            self.postgres.register_ground_truth(
                isa=isa,
                version=version,
                minio_path=minio_path,
                row_count=len(df),
                metadata={"columns": list(df.columns)},
            )

            results[isa] = {
                "version": version,
                "row_count": len(df),
                "minio_path": minio_path,
            }

            logger.info(f"Ingested GT for {isa.value}: {len(df)} rows")

        return results

    def ingest_train_test_files(
        self,
        data_dir: Path,
        version: Optional[str] = None,
    ) -> dict[ISA, dict]:
        """Ingest pre-split train/test files from SLIDE-x-ML.

        Files follow naming convention:
        {ISA}_train_test.csv
        """
        version = version or datetime.now().strftime("%Y%m%d_%H%M%S")
        results = {}

        for data_file in data_dir.glob("*_train_test.csv"):
            isa = self.detect_isa(data_file.stem)
            if not isa:
                logger.warning(f"Could not detect ISA for: {data_file.name}")
                continue

            df = self.load_csv_safely(data_file)
            if df is None:
                continue

            # Upload to MinIO (cleaned bucket)
            minio_path = self.minio.upload_dataframe(
                df=df,
                bucket=self.settings.minio.bucket_cleaned,
                path=f"{isa.value}/{version}/train_test.parquet",
                format="parquet",
            )

            results[isa] = {
                "version": version,
                "row_count": len(df),
                "column_count": len(df.columns),
                "minio_path": minio_path,
                "columns": list(df.columns),
            }

            logger.info(f"Ingested train_test for {isa.value}: {len(df)} rows")

        return results
