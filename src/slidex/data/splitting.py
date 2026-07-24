"""Data splitting module for train/val/test sets."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import pandas as pd
from sklearn.model_selection import train_test_split

from slidex.config import get_settings, ISA, SplitType
from slidex.data.loaders import MinioLoader, PostgresLoader

logger = logging.getLogger(__name__)


@dataclass
class SplitResult:
    """Result of a data split operation."""
    isa: ISA
    version: str
    train_path: str
    val_path: Optional[str]
    test_path: str
    train_rows: int
    val_rows: int
    test_rows: int
    total_rows: int
    columns: list[str]


class DataSplitter:
    """Handles train/val/test splitting with persistence."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self.minio = MinioLoader(self.settings)
        self.postgres = PostgresLoader(self.settings)

    def split_dataframe(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_state: int = 42,
        stratify_column: str = None,
    ) -> tuple[pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame]:
        """Split DataFrame into train, validation, and test sets.

        Args:
            df: Input DataFrame
            test_size: Proportion for test set
            val_size: Proportion for validation set (0 to skip)
            random_state: Random seed for reproducibility
            stratify_column: Column for stratified splitting

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        stratify = df[stratify_column] if stratify_column else None

        # First split: train+val vs test
        train_val, test = train_test_split(
            df,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify,
        )

        # Second split: train vs val (if val_size > 0)
        val = None
        if val_size > 0:
            # Adjust val_size relative to train_val
            relative_val_size = val_size / (1 - test_size)

            stratify_tv = (
                train_val[stratify_column]
                if stratify_column and stratify_column in train_val.columns
                else None
            )

            train, val = train_test_split(
                train_val,
                test_size=relative_val_size,
                random_state=random_state,
                stratify=stratify_tv,
            )
        else:
            train = train_val

        logger.info(
            f"Split: train={len(train)}, val={len(val) if val is not None else 0}, "
            f"test={len(test)}"
        )

        return train, val, test

    def split_and_save(
        self,
        df: pd.DataFrame,
        isa: ISA,
        version: Optional[str] = None,
        test_size: float = None,
        val_size: float = None,
        random_state: int = None,
        stratify_column: str = None,
    ) -> SplitResult:
        """Split data and save to MinIO + register in PostgreSQL.

        Args:
            df: Input DataFrame
            isa: ISA type
            version: Version tag (auto-generated if None)
            test_size: Test set proportion
            val_size: Validation set proportion
            random_state: Random seed
            stratify_column: Column for stratified splitting

        Returns:
            SplitResult with paths and statistics
        """
        version = version or datetime.now().strftime("%Y%m%d_%H%M%S")
        test_size = test_size or self.settings.training.test_size
        val_size = val_size or self.settings.training.val_size
        random_state = random_state or self.settings.training.random_state

        # Perform split
        train_df, val_df, test_df = self.split_dataframe(
            df=df,
            test_size=test_size,
            val_size=val_size,
            random_state=random_state,
            stratify_column=stratify_column,
        )

        columns = list(df.columns)

        # Upload train set
        train_path = self.minio.upload_dataframe(
            df=train_df,
            bucket=self.settings.minio.bucket_cleaned,
            path=f"{isa.value}/{version}/train.parquet",
            format="parquet",
        )
        train_hash = self.minio.compute_hash(train_df)

        self.postgres.register_split(
            isa=isa,
            version=version,
            split_type=SplitType.TRAIN.value,
            minio_path=train_path,
            row_count=len(train_df),
            column_count=len(columns),
            hash_sha256=train_hash,
            metadata={
                "random_state": random_state,
                "columns": columns,
            },
        )

        # Upload validation set (if exists)
        val_path = None
        val_rows = 0
        if val_df is not None:
            val_path = self.minio.upload_dataframe(
                df=val_df,
                bucket=self.settings.minio.bucket_cleaned,
                path=f"{isa.value}/{version}/val.parquet",
                format="parquet",
            )
            val_hash = self.minio.compute_hash(val_df)
            val_rows = len(val_df)

            self.postgres.register_split(
                isa=isa,
                version=version,
                split_type=SplitType.VALIDATION.value,
                minio_path=val_path,
                row_count=val_rows,
                column_count=len(columns),
                hash_sha256=val_hash,
                metadata={
                    "random_state": random_state,
                    "columns": columns,
                },
            )

        # Upload test set
        test_path = self.minio.upload_dataframe(
            df=test_df,
            bucket=self.settings.minio.bucket_cleaned,
            path=f"{isa.value}/{version}/test.parquet",
            format="parquet",
        )
        test_hash = self.minio.compute_hash(test_df)

        self.postgres.register_split(
            isa=isa,
            version=version,
            split_type=SplitType.TEST.value,
            minio_path=test_path,
            row_count=len(test_df),
            column_count=len(columns),
            hash_sha256=test_hash,
            metadata={
                "random_state": random_state,
                "columns": columns,
            },
        )

        result = SplitResult(
            isa=isa,
            version=version,
            train_path=train_path,
            val_path=val_path,
            test_path=test_path,
            train_rows=len(train_df),
            val_rows=val_rows,
            test_rows=len(test_df),
            total_rows=len(df),
            columns=columns,
        )

        logger.info(
            f"Saved splits for {isa.value} v{version}: "
            f"train={result.train_rows}, val={result.val_rows}, test={result.test_rows}"
        )

        return result

    def load_split(
        self,
        isa: ISA,
        version: str,
        split_type: SplitType,
    ) -> pd.DataFrame:
        """Load a split from MinIO.

        Args:
            isa: ISA type
            version: Version tag
            split_type: Type of split (train, val, test)

        Returns:
            DataFrame with the split data
        """
        path = f"{isa.value}/{version}/{split_type.value}.parquet"

        df = self.minio.download_dataframe(
            bucket=self.settings.minio.bucket_cleaned,
            path=path,
            format="parquet",
        )

        logger.info(f"Loaded {split_type.value} split for {isa.value}: {len(df)} rows")
        return df

    def load_all_splits(
        self,
        isa: ISA,
        version: str,
    ) -> dict[SplitType, pd.DataFrame]:
        """Load all splits for an ISA version.

        Returns:
            Dictionary mapping SplitType to DataFrame
        """
        splits = {}

        for split_type in SplitType:
            try:
                df = self.load_split(isa, version, split_type)
                splits[split_type] = df
            except Exception as e:
                if split_type != SplitType.VALIDATION:
                    logger.error(f"Error loading {split_type.value}: {e}")
                # Validation split is optional

        return splits

    def get_latest_version(self, isa: ISA) -> Optional[str]:
        """Get the latest version for an ISA."""
        split = self.postgres.get_latest_split(isa, SplitType.TRAIN.value)
        if split:
            return split["version"]
        return None
