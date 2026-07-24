"""Feature engineering module for SLIDE-x."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from slidex.config import get_settings, ISA, TargetType
from slidex.data.loaders import MinioLoader, PostgresLoader

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Handles feature engineering for SLIDE-x datasets."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self.minio = MinioLoader(self.settings)
        self.postgres = PostgresLoader(self.settings)

    def add_event_timestamp(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add event_timestamp column for Feast compatibility."""
        df = df.copy()
        if "event_timestamp" not in df.columns:
            df["event_timestamp"] = datetime.now(timezone.utc)
        return df

    def add_benchmark_id(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add benchmark_id column as primary key."""
        df = df.copy()
        if "benchmark_id" not in df.columns:
            df["benchmark_id"] = range(len(df))
        return df

    def extract_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract derived features from existing columns."""
        df = df.copy()

        # Instruction ratios (if columns exist)
        if "branch_count" in df.columns and "num_instructions" in df.columns:
            df["branch_ratio"] = df["branch_count"] / df["num_instructions"].replace(0, 1)

        if "memory_read_count" in df.columns and "memory_write_count" in df.columns:
            total_mem = df["memory_read_count"] + df["memory_write_count"]
            if "num_instructions" in df.columns:
                df["memory_ops_ratio"] = total_mem / df["num_instructions"].replace(0, 1)
            df["memory_read_write_ratio"] = (
                df["memory_read_count"] / df["memory_write_count"].replace(0, 1)
            )

        # Complexity ratios
        if "loop_count" in df.columns and "num_basic_blocks" in df.columns:
            df["loop_density"] = df["loop_count"] / df["num_basic_blocks"].replace(0, 1)

        if "mul_div_count" in df.columns and "int_ops_count" in df.columns:
            df["heavy_ops_ratio"] = (
                df["mul_div_count"] / df["int_ops_count"].replace(0, 1)
            )

        return df

    def normalize_features(
        self,
        df: pd.DataFrame,
        method: str = "standard",
        exclude_columns: list[str] = None,
    ) -> tuple[pd.DataFrame, dict]:
        """Normalize numeric features.

        Args:
            df: Input DataFrame
            method: 'standard' (z-score) or 'minmax'
            exclude_columns: Columns to exclude from normalization

        Returns:
            Tuple of (normalized_df, normalization_params)
        """
        df = df.copy()
        exclude_columns = exclude_columns or [
            "benchmark_id", "event_timestamp", "isa_id"
        ]

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        cols_to_normalize = [c for c in numeric_cols if c not in exclude_columns]

        params = {}

        for col in cols_to_normalize:
            if method == "standard":
                mean = df[col].mean()
                std = df[col].std()
                if std > 0:
                    df[col] = (df[col] - mean) / std
                params[col] = {"method": "standard", "mean": mean, "std": std}
            elif method == "minmax":
                min_val = df[col].min()
                max_val = df[col].max()
                if max_val > min_val:
                    df[col] = (df[col] - min_val) / (max_val - min_val)
                params[col] = {"method": "minmax", "min": min_val, "max": max_val}

        return df, params

    def engineer_features(
        self,
        df: pd.DataFrame,
        isa: ISA,
        version: Optional[str] = None,
        normalize: bool = False,
        save_to_minio: bool = True,
    ) -> tuple[pd.DataFrame, dict]:
        """Full feature engineering pipeline.

        Args:
            df: Input DataFrame (cleaned data)
            isa: ISA type
            version: Version tag
            normalize: Whether to normalize features
            save_to_minio: Whether to save to MinIO

        Returns:
            Tuple of (engineered_df, metadata)
        """
        version = version or datetime.now().strftime("%Y%m%d_%H%M%S")
        metadata = {
            "isa": isa.value,
            "version": version,
            "original_columns": list(df.columns),
        }

        # Add required columns
        df = self.add_benchmark_id(df)
        df = self.add_event_timestamp(df)

        # Extract derived features
        df = self.extract_derived_features(df)

        # Normalize if requested
        norm_params = {}
        if normalize:
            df, norm_params = self.normalize_features(df)
            metadata["normalization_params"] = norm_params

        metadata["final_columns"] = list(df.columns)
        metadata["num_features"] = len(df.columns)
        metadata["num_samples"] = len(df)

        # Save to MinIO
        if save_to_minio:
            minio_path = self.minio.upload_dataframe(
                df=df,
                bucket=self.settings.minio.bucket_features,
                path=f"{isa.value}/{version}/features.parquet",
                format="parquet",
            )
            metadata["minio_path"] = minio_path

        logger.info(
            f"Engineered features for {isa.value}: "
            f"{metadata['num_features']} features, {metadata['num_samples']} samples"
        )

        return df, metadata

    def prepare_for_feast(
        self,
        df: pd.DataFrame,
        isa: ISA,
        version: str,
    ) -> dict[str, pd.DataFrame]:
        """Prepare DataFrames for Feast feature views.

        Splits the data into separate DataFrames for SW features, HW features,
        and targets as expected by Feast feature views.

        Returns:
            Dictionary with 'sw_features', 'hw_features', 'targets' DataFrames
        """
        df = df.copy()

        # Ensure required columns
        df = self.add_benchmark_id(df)
        df = self.add_event_timestamp(df)

        # Common columns for all views
        common_cols = ["benchmark_id", "event_timestamp"]

        # SW feature columns (code-level metrics)
        sw_cols = [
            "num_instructions", "num_basic_blocks", "num_functions",
            "cyclomatic_complexity", "loop_depth_max", "loop_count",
            "branch_count", "branch_ratio", "memory_read_count",
            "memory_write_count", "memory_ops_ratio", "stack_usage",
            "int_ops_count", "float_ops_count", "mul_div_count",
            "uses_float", "data_type",
        ]

        # HW feature columns (architecture characteristics)
        hw_cols = [
            "word_size", "endianness", "isa_type", "pipeline_stages",
            "issue_width", "l1_cache_size_kb", "l2_cache_size_kb",
            "cache_line_size", "clock_frequency_mhz", "cpi_base",
            "lut_count", "ff_count", "bram_count", "dsp_count",
        ]

        # Target columns
        target_cols = [
            "clock_cycles", "execution_time_us", "power_mw",
            "area_mm2", "energy_uj",
        ]

        def select_existing_cols(df: pd.DataFrame, cols: list[str]) -> list[str]:
            return [c for c in cols if c in df.columns]

        result = {}

        # SW features DataFrame
        sw_existing = select_existing_cols(df, sw_cols)
        if sw_existing:
            result["sw_features"] = df[common_cols + sw_existing].copy()

        # HW features DataFrame
        hw_existing = select_existing_cols(df, hw_cols)
        if hw_existing:
            result["hw_features"] = df[common_cols + hw_existing].copy()

        # Targets DataFrame
        target_existing = select_existing_cols(df, target_cols)
        if target_existing:
            result["targets"] = df[common_cols + target_existing].copy()

        # Save each to MinIO
        for name, sub_df in result.items():
            self.minio.upload_dataframe(
                df=sub_df,
                bucket=self.settings.minio.bucket_features,
                path=f"{isa.value}/{version}/{name}.parquet",
                format="parquet",
            )
            logger.info(f"Saved {name} for {isa.value}: {len(sub_df)} rows")

        return result
