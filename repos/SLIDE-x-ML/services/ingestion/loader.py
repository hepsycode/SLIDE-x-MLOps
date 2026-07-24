"""Data Loader for SLIDE-x-ML ingestion service."""

import hashlib
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from minio import Minio
from minio.error import S3Error

from config.settings import ISAType, get_settings
from services.ingestion.parser import CSVParser

logger = logging.getLogger(__name__)


class DataLoader:
    """Load and store SLIDE-x datasets."""

    def __init__(self):
        self.settings = get_settings()
        self.parser = CSVParser()
        self._minio_client: Optional[Minio] = None

    @property
    def minio(self) -> Minio:
        """Lazy-load MinIO client."""
        if self._minio_client is None:
            self._minio_client = Minio(
                self.settings.minio.endpoint,
                access_key=self.settings.minio.access_key,
                secret_key=self.settings.minio.secret_key,
                secure=self.settings.minio.secure,
            )
            # Ensure bucket exists
            if not self._minio_client.bucket_exists(self.settings.minio.bucket):
                self._minio_client.make_bucket(self.settings.minio.bucket)
        return self._minio_client

    def compute_hash(self, df: pd.DataFrame) -> str:
        """Compute SHA256 hash of DataFrame content."""
        content = df.to_csv(index=False).encode("utf-8")
        return hashlib.sha256(content).hexdigest()[:16]

    def generate_version(self, prefix: str = "") -> str:
        """Generate version string with timestamp."""
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        return f"{prefix}{timestamp}" if prefix else timestamp

    def ingest_csv(
        self,
        filepath: Path,
        isa: Optional[ISAType] = None,
        version: Optional[str] = None,
    ) -> dict:
        """Ingest a CSV file into the data lake.

        Args:
            filepath: Path to CSV file
            isa: Override ISA detection
            version: Override version generation

        Returns:
            Ingestion result metadata
        """
        filepath = Path(filepath)
        logger.info(f"Ingesting file: {filepath}")

        # Parse CSV with metadata
        df, metadata = self.parser.parse_with_metadata(filepath)

        # Determine ISA
        detected_isa = isa or ISAType(metadata["isa"]) if metadata["isa"] else None
        if detected_isa is None:
            raise ValueError(f"Could not detect ISA for file: {filepath}")

        # Generate version if not provided
        version = version or self.generate_version()

        # Compute hash for lineage
        data_hash = self.compute_hash(df)

        # Validate schema
        validation = self.parser.validate_schema(df, detected_isa)
        if not validation["valid"]:
            logger.warning(f"Schema validation warnings: {validation['errors']}")

        # Convert to parquet and upload
        object_path = f"raw/{detected_isa.value}/{version}/{metadata['file_type']}.parquet"
        self._upload_parquet(df, object_path)

        # Prepare result metadata
        result = {
            "status": "success",
            "source_file": str(filepath),
            "isa": detected_isa.value,
            "version": version,
            "file_type": metadata["file_type"],
            "object_path": object_path,
            "row_count": len(df),
            "column_count": len(df.columns),
            "data_hash": data_hash,
            "ingestion_time": datetime.utcnow().isoformat(),
            "validation": validation,
        }

        logger.info(f"Ingestion complete: {object_path}")
        return result

    def ingest_directory(
        self,
        directory: Path,
        isa: Optional[ISAType] = None,
        version: Optional[str] = None,
    ) -> list[dict]:
        """Ingest all CSV files from a directory.

        Args:
            directory: Path to directory containing CSV files
            isa: Override ISA detection for all files
            version: Shared version for all files

        Returns:
            List of ingestion results
        """
        directory = Path(directory)
        version = version or self.generate_version()

        results = []
        csv_files = list(directory.glob("*.csv"))

        logger.info(f"Found {len(csv_files)} CSV files in {directory}")

        for csv_file in csv_files:
            try:
                result = self.ingest_csv(csv_file, isa=isa, version=version)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to ingest {csv_file}: {e}")
                results.append({
                    "status": "error",
                    "source_file": str(csv_file),
                    "error": str(e),
                })

        return results

    def _upload_parquet(self, df: pd.DataFrame, object_path: str) -> None:
        """Upload DataFrame as parquet to MinIO."""
        table = pa.Table.from_pandas(df)

        # Write to bytes buffer
        buffer = pa.BufferOutputStream()
        pq.write_table(table, buffer)
        data = buffer.getvalue().to_pybytes()

        # Upload to MinIO
        from io import BytesIO

        self.minio.put_object(
            bucket_name=self.settings.minio.bucket,
            object_name=object_path,
            data=BytesIO(data),
            length=len(data),
            content_type="application/octet-stream",
        )

    def load_parquet(self, object_path: str) -> pd.DataFrame:
        """Load parquet file from MinIO."""
        try:
            response = self.minio.get_object(
                bucket_name=self.settings.minio.bucket,
                object_name=object_path,
            )
            data = response.read()
            response.close()
            response.release_conn()

            # Read parquet from bytes
            from io import BytesIO

            table = pq.read_table(BytesIO(data))
            return table.to_pandas()

        except S3Error as e:
            logger.error(f"Failed to load {object_path}: {e}")
            raise

    def list_datasets(self, isa: Optional[ISAType] = None, stage: str = "raw") -> list[dict]:
        """List available datasets in storage.

        Args:
            isa: Filter by ISA type
            stage: Dataset stage (raw, cleaned, features, splits)

        Returns:
            List of dataset metadata dicts
        """
        prefix = f"{stage}/{isa.value}/" if isa else f"{stage}/"

        datasets = []
        objects = self.minio.list_objects(
            bucket_name=self.settings.minio.bucket,
            prefix=prefix,
            recursive=True,
        )

        for obj in objects:
            if obj.object_name.endswith(".parquet"):
                parts = obj.object_name.split("/")
                datasets.append({
                    "object_path": obj.object_name,
                    "isa": parts[1] if len(parts) > 1 else None,
                    "version": parts[2] if len(parts) > 2 else None,
                    "file_type": parts[3].replace(".parquet", "") if len(parts) > 3 else None,
                    "size": obj.size,
                    "last_modified": obj.last_modified.isoformat() if obj.last_modified else None,
                })

        return datasets

    def load_aggregated_train_test(self, isa: ISAType) -> pd.DataFrame:
        """Load the most recent aggregated train_test CSV file for an ISA.

        This method finds all CSV files matching the pattern:
        {isa}/.../*_train_test.csv
        and loads only the most recently modified one to avoid duplicates
        from multiple pipeline runs.

        Args:
            isa: ISA type to load data for

        Returns:
            DataFrame with train_test data

        Raises:
            FileNotFoundError: If no train_test files found for ISA
        """
        logger.info(f"Loading aggregated train_test data for {isa.value}...")

        # List all objects in raw bucket for this ISA
        prefix = f"{isa.value}/"
        objects = self.minio.list_objects(
            bucket_name="raw",
            prefix=prefix,
            recursive=True,
        )

        # Filter for _train_test.csv files
        train_test_files = []
        for obj in objects:
            if obj.object_name.endswith("_train_test.csv"):
                train_test_files.append({
                    "object_name": obj.object_name,
                    "size": obj.size,
                    "last_modified": obj.last_modified,
                })

        if not train_test_files:
            raise FileNotFoundError(
                f"No train_test CSV files found for ISA '{isa.value}' in bucket 'raw'. "
                f"Run aggregation first: slidex-ml aggregate {isa.value}"
            )

        logger.info(f"Found {len(train_test_files)} train_test CSV file(s) in MinIO")

        # Use only the most recent file to avoid duplicate data
        latest = max(train_test_files, key=lambda f: f["last_modified"])
        logger.info(f"  Using most recent: {latest['object_name']}")

        response = self.minio.get_object(
            bucket_name="raw",
            object_name=latest["object_name"],
        )
        data = response.read()
        response.close()
        response.release_conn()

        from io import BytesIO
        df = pd.read_csv(BytesIO(data))

        logger.info(f"✓ Loaded {len(df)} rows from {latest['object_name']}")
        return df
