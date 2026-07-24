"""Data cleaning and validation module."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from slidex.config import get_settings, ISA, TargetType

logger = logging.getLogger(__name__)

# Target column mappings (from various naming conventions to standard names)
TARGET_COLUMN_MAPPINGS = {
    TargetType.CLOCK_CYCLES: [
        "clockCycles", "clock_cycles", "ClockCycles", "cycles", "Cycles",
        "clockcycles", "clock_cycle", "ClockCycle"
    ],
    TargetType.EXECUTION_TIME: [
        "executionTime", "execution_time", "ExecutionTime", "time", "Time",
        "exec_time", "execTime", "runtime", "RunTime"
    ],
    TargetType.POWER: [
        "power", "Power", "powerConsumption", "power_consumption",
        "PowerConsumption", "power_mw", "Power_mW"
    ],
    TargetType.AREA: [
        "area", "Area", "areaUsage", "area_usage", "AreaUsage",
        "area_mm2", "Area_mm2"
    ],
}


class DataCleaner:
    """Handles data cleaning, validation, and standardization."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()

    def standardize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names to snake_case."""
        df = df.copy()

        # Convert to snake_case
        def to_snake_case(name: str) -> str:
            import re
            # Insert underscore before uppercase letters
            s1 = re.sub('(.)([A-Z][a-z]+)', r'\1_\2', name)
            # Insert underscore before uppercase followed by lowercase
            s2 = re.sub('([a-z0-9])([A-Z])', r'\1_\2', s1)
            return s2.lower().replace(' ', '_').replace('-', '_')

        df.columns = [to_snake_case(c) for c in df.columns]
        return df

    def identify_target_columns(
        self,
        df: pd.DataFrame,
        targets: list[TargetType] = None,
    ) -> dict[TargetType, str]:
        """Identify target columns in the dataset.

        Returns mapping from TargetType to actual column name.
        """
        targets = targets or list(TargetType)
        found = {}

        for target_type in targets:
            possible_names = TARGET_COLUMN_MAPPINGS.get(target_type, [])
            for name in possible_names:
                # Check both original and snake_case versions
                if name in df.columns:
                    found[target_type] = name
                    break
                snake_name = name.lower().replace(' ', '_')
                if snake_name in df.columns:
                    found[target_type] = snake_name
                    break

        return found

    def remove_duplicates(
        self,
        df: pd.DataFrame,
        subset: list[str] = None,
    ) -> pd.DataFrame:
        """Remove duplicate rows."""
        original_len = len(df)
        df = df.drop_duplicates(subset=subset)
        removed = original_len - len(df)
        if removed > 0:
            logger.info(f"Removed {removed} duplicate rows")
        return df

    def handle_missing_values(
        self,
        df: pd.DataFrame,
        strategy: str = "drop",
        fill_value: Optional[float] = None,
    ) -> pd.DataFrame:
        """Handle missing values.

        Args:
            df: Input DataFrame
            strategy: 'drop', 'fill_mean', 'fill_median', 'fill_value'
            fill_value: Value to use if strategy is 'fill_value'
        """
        missing_before = df.isnull().sum().sum()

        if strategy == "drop":
            df = df.dropna()
        elif strategy == "fill_mean":
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        elif strategy == "fill_median":
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        elif strategy == "fill_value" and fill_value is not None:
            df = df.fillna(fill_value)

        missing_after = df.isnull().sum().sum()
        if missing_before > missing_after:
            logger.info(
                f"Handled {missing_before - missing_after} missing values "
                f"(strategy: {strategy})"
            )

        return df

    def remove_outliers(
        self,
        df: pd.DataFrame,
        columns: list[str] = None,
        method: str = "iqr",
        threshold: float = 1.5,
    ) -> pd.DataFrame:
        """Remove outliers from numeric columns.

        Args:
            df: Input DataFrame
            columns: Columns to check (None = all numeric)
            method: 'iqr' or 'zscore'
            threshold: IQR multiplier or z-score threshold
        """
        df = df.copy()
        columns = columns or df.select_dtypes(include=[np.number]).columns.tolist()

        original_len = len(df)
        mask = pd.Series([True] * len(df), index=df.index)

        for col in columns:
            if col not in df.columns:
                continue

            if method == "iqr":
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - threshold * IQR
                upper = Q3 + threshold * IQR
                mask &= (df[col] >= lower) & (df[col] <= upper)
            elif method == "zscore":
                mean = df[col].mean()
                std = df[col].std()
                if std > 0:
                    z_scores = np.abs((df[col] - mean) / std)
                    mask &= z_scores <= threshold

        df = df[mask]
        removed = original_len - len(df)
        if removed > 0:
            logger.info(f"Removed {removed} outlier rows (method: {method})")

        return df

    def select_numeric_features(
        self,
        df: pd.DataFrame,
        exclude_patterns: list[str] = None,
    ) -> pd.DataFrame:
        """Select only numeric columns, excluding specified patterns."""
        exclude_patterns = exclude_patterns or ["__source", "index", "id"]

        numeric_df = df.select_dtypes(include=[np.number])

        # Remove columns matching exclude patterns
        cols_to_drop = []
        for col in numeric_df.columns:
            for pattern in exclude_patterns:
                if pattern.lower() in col.lower():
                    cols_to_drop.append(col)
                    break

        numeric_df = numeric_df.drop(columns=cols_to_drop, errors="ignore")
        return numeric_df

    def clean_dataset(
        self,
        df: pd.DataFrame,
        isa: ISA,
        targets: list[TargetType] = None,
        remove_duplicates: bool = True,
        handle_missing: str = "drop",
        remove_outliers: bool = False,
        outlier_threshold: float = 3.0,
    ) -> tuple[pd.DataFrame, dict]:
        """Full cleaning pipeline.

        Returns:
            Tuple of (cleaned_df, metadata)
        """
        targets = targets or [
            TargetType.CLOCK_CYCLES,
            TargetType.EXECUTION_TIME,
            TargetType.POWER,
            TargetType.AREA,
        ]

        metadata = {
            "isa": isa.value,
            "original_rows": len(df),
            "original_columns": len(df.columns),
        }

        # Standardize column names
        df = self.standardize_column_names(df)

        # Identify targets
        target_mapping = self.identify_target_columns(df, targets)
        metadata["target_columns"] = {k.value: v for k, v in target_mapping.items()}

        if not target_mapping:
            logger.warning(f"No target columns found for {isa.value}")

        # Remove duplicates
        if remove_duplicates:
            df = self.remove_duplicates(df)

        # Handle missing values
        df = self.handle_missing_values(df, strategy=handle_missing)

        # Remove outliers
        if remove_outliers:
            df = self.remove_outliers(
                df, method="zscore", threshold=outlier_threshold
            )

        # Select numeric features
        df = self.select_numeric_features(df)

        metadata["final_rows"] = len(df)
        metadata["final_columns"] = len(df.columns)
        metadata["columns"] = list(df.columns)
        metadata["rows_removed"] = metadata["original_rows"] - metadata["final_rows"]

        logger.info(
            f"Cleaned {isa.value}: {metadata['original_rows']} -> {metadata['final_rows']} rows"
        )

        return df, metadata
