"""Data loaders for MinIO and PostgreSQL."""

from __future__ import annotations

import hashlib
import io
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional

import pandas as pd
from minio import Minio
from minio.error import S3Error
import psycopg2
from psycopg2.extras import RealDictCursor

from slidex.config import get_settings, ISA

logger = logging.getLogger(__name__)


class MinioLoader:
    """MinIO S3-compatible storage loader."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self._client: Optional[Minio] = None

    @property
    def client(self) -> Minio:
        """Lazy initialization of MinIO client."""
        if self._client is None:
            self._client = Minio(
                endpoint=self.settings.minio.endpoint,
                access_key=self.settings.minio.access_key,
                secret_key=self.settings.minio.secret_key,
                secure=self.settings.minio.secure,
            )
        return self._client

    def ensure_bucket(self, bucket: str) -> None:
        """Create bucket if it doesn't exist."""
        try:
            if not self.client.bucket_exists(bucket):
                self.client.make_bucket(bucket)
                logger.info(f"Created bucket: {bucket}")
        except S3Error as e:
            logger.error(f"Error ensuring bucket {bucket}: {e}")
            raise

    def upload_dataframe(
        self,
        df: pd.DataFrame,
        bucket: str,
        path: str,
        format: str = "parquet",
    ) -> str:
        """Upload DataFrame to MinIO.

        Args:
            df: DataFrame to upload
            bucket: Target bucket name
            path: Object path within bucket
            format: File format ('parquet' or 'csv')

        Returns:
            Full MinIO path (bucket/path)
        """
        self.ensure_bucket(bucket)

        buffer = io.BytesIO()
        if format == "parquet":
            df.to_parquet(buffer, index=False)
            content_type = "application/octet-stream"
        else:
            df.to_csv(buffer, index=False)
            content_type = "text/csv"

        buffer.seek(0)
        size = buffer.getbuffer().nbytes

        self.client.put_object(
            bucket_name=bucket,
            object_name=path,
            data=buffer,
            length=size,
            content_type=content_type,
        )

        full_path = f"{bucket}/{path}"
        logger.info(f"Uploaded DataFrame to {full_path} ({size} bytes)")
        return full_path

    def download_dataframe(
        self,
        bucket: str,
        path: str,
        format: str = "parquet",
    ) -> pd.DataFrame:
        """Download DataFrame from MinIO.

        Args:
            bucket: Source bucket name
            path: Object path within bucket
            format: File format ('parquet' or 'csv')

        Returns:
            Downloaded DataFrame
        """
        try:
            response = self.client.get_object(bucket, path)
            buffer = io.BytesIO(response.read())

            if format == "parquet":
                df = pd.read_parquet(buffer)
            else:
                df = pd.read_csv(buffer)

            logger.info(f"Downloaded DataFrame from {bucket}/{path}")
            return df
        except S3Error as e:
            logger.error(f"Error downloading {bucket}/{path}: {e}")
            raise
        finally:
            response.close()
            response.release_conn()

    def upload_file(
        self,
        local_path: Path,
        bucket: str,
        remote_path: str,
    ) -> str:
        """Upload local file to MinIO."""
        self.ensure_bucket(bucket)

        self.client.fput_object(
            bucket_name=bucket,
            object_name=remote_path,
            file_path=str(local_path),
        )

        full_path = f"{bucket}/{remote_path}"
        logger.info(f"Uploaded {local_path} to {full_path}")
        return full_path

    def list_objects(
        self,
        bucket: str,
        prefix: str = "",
        recursive: bool = True,
    ) -> list[str]:
        """List objects in bucket."""
        try:
            objects = self.client.list_objects(
                bucket, prefix=prefix, recursive=recursive
            )
            return [obj.object_name for obj in objects]
        except S3Error as e:
            logger.error(f"Error listing {bucket}/{prefix}: {e}")
            return []

    def compute_hash(self, df: pd.DataFrame) -> str:
        """Compute SHA256 hash of DataFrame for versioning."""
        buffer = io.BytesIO()
        df.to_parquet(buffer, index=False)
        return hashlib.sha256(buffer.getvalue()).hexdigest()


class PostgresLoader:
    """PostgreSQL database loader."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()

    @contextmanager
    def connection(self) -> Generator[psycopg2.extensions.connection, None, None]:
        """Context manager for database connections."""
        conn = psycopg2.connect(self.settings.postgres.dsn)
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def cursor(
        self, commit: bool = False
    ) -> Generator[psycopg2.extensions.cursor, None, None]:
        """Context manager for database cursors."""
        with self.connection() as conn:
            cur = conn.cursor(cursor_factory=RealDictCursor)
            try:
                yield cur
                if commit:
                    conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                cur.close()

    def register_split(
        self,
        isa: ISA,
        version: str,
        split_type: str,
        minio_path: str,
        row_count: int,
        column_count: int,
        hash_sha256: Optional[str] = None,
        metadata: dict = None,
    ) -> int:
        """Register a data split in the database."""
        with self.cursor(commit=True) as cur:
            cur.execute(
                """
                INSERT INTO data.splits
                    (isa, version, split_type, minio_path, row_count, column_count, hash_sha256, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (isa, version, split_type)
                DO UPDATE SET
                    minio_path = EXCLUDED.minio_path,
                    row_count = EXCLUDED.row_count,
                    column_count = EXCLUDED.column_count,
                    hash_sha256 = EXCLUDED.hash_sha256,
                    metadata = EXCLUDED.metadata,
                    created_at = NOW()
                RETURNING id
                """,
                (
                    isa.value,
                    version,
                    split_type,
                    minio_path,
                    row_count,
                    column_count,
                    hash_sha256,
                    psycopg2.extras.Json(metadata or {}),
                ),
            )
            result = cur.fetchone()
            return result["id"]

    def register_ground_truth(
        self,
        isa: ISA,
        version: str,
        minio_path: str,
        row_count: int,
        metadata: dict = None,
    ) -> int:
        """Register ground truth data."""
        with self.cursor(commit=True) as cur:
            cur.execute(
                """
                INSERT INTO data.ground_truth
                    (isa, version, minio_path, row_count, metadata)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (isa, version)
                DO UPDATE SET
                    minio_path = EXCLUDED.minio_path,
                    row_count = EXCLUDED.row_count,
                    metadata = EXCLUDED.metadata,
                    created_at = NOW()
                RETURNING id
                """,
                (
                    isa.value,
                    version,
                    minio_path,
                    row_count,
                    psycopg2.extras.Json(metadata or {}),
                ),
            )
            result = cur.fetchone()
            return result["id"]

    def get_latest_split(
        self, isa: ISA, split_type: str
    ) -> Optional[dict]:
        """Get the latest split for an ISA."""
        with self.cursor() as cur:
            cur.execute(
                """
                SELECT * FROM data.splits
                WHERE isa = %s AND split_type = %s
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (isa.value, split_type),
            )
            return cur.fetchone()

    def get_splits_by_version(
        self, isa: ISA, version: str
    ) -> list[dict]:
        """Get all splits for a specific version."""
        with self.cursor() as cur:
            cur.execute(
                """
                SELECT * FROM data.splits
                WHERE isa = %s AND version = %s
                ORDER BY split_type
                """,
                (isa.value, version),
            )
            return cur.fetchall()

    def register_training_run(
        self,
        mlflow_run_id: str,
        isa: ISA,
        model_type: str,
        targets: list[str],
        split_version: str,
        hyperparameters: dict = None,
        metrics: dict = None,
        feature_count: int = None,
        train_samples: int = None,
        test_samples: int = None,
        training_duration: float = None,
    ) -> int:
        """Register a training run."""
        with self.cursor(commit=True) as cur:
            cur.execute(
                """
                INSERT INTO experiments.runs
                    (mlflow_run_id, isa, model_type, targets, split_version,
                     hyperparameters, metrics, feature_count, train_samples,
                     test_samples, training_duration_seconds)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (mlflow_run_id) DO UPDATE SET
                    metrics = EXCLUDED.metrics,
                    training_duration_seconds = EXCLUDED.training_duration_seconds
                RETURNING id
                """,
                (
                    mlflow_run_id,
                    isa.value,
                    model_type,
                    targets,
                    split_version,
                    psycopg2.extras.Json(hyperparameters or {}),
                    psycopg2.extras.Json(metrics or {}),
                    feature_count,
                    train_samples,
                    test_samples,
                    training_duration,
                ),
            )
            result = cur.fetchone()
            return result["id"]

    def register_drift_run(
        self,
        isa: ISA,
        reference_version: str,
        current_version: str,
        drift_share: float,
        drifted_columns: int,
        total_columns: int,
        drift_detected: bool,
        should_retrain: bool,
        report_path: str = None,
        metadata: dict = None,
    ) -> int:
        """Register a drift detection run."""
        with self.cursor(commit=True) as cur:
            cur.execute(
                """
                INSERT INTO monitoring.drift_runs
                    (isa, reference_version, current_version, drift_share,
                     drifted_columns, total_columns, drift_detected,
                     should_retrain, report_path, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    isa.value,
                    reference_version,
                    current_version,
                    drift_share,
                    drifted_columns,
                    total_columns,
                    drift_detected,
                    should_retrain,
                    report_path,
                    psycopg2.extras.Json(metadata or {}),
                ),
            )
            result = cur.fetchone()
            return result["id"]
