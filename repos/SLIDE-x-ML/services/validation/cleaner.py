"""Data Cleaner for SLIDE-x-ML validation service."""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import (
    ISAType,
    TargetType,
    get_all_target_columns,
    get_settings,
    get_targets_for_isa,
    is_hw_isa,
    validate_target_for_isa,
)

logger = logging.getLogger(__name__)


class DataCleaner:
    """Clean and preprocess SLIDE-x datasets."""

    # Column name mappings for normalization
    COLUMN_MAPPINGS = {
        # Target columns
        "clock_cycles": "clockCycles",
        "ClockCycles": "clockCycles",
        "assembly_instr": "assemblyInstr",
        "AssemblyInstr": "assemblyInstr",
        # Halstead metrics
        "total_operators": "Total_Operators",
        "TotalOperators": "Total_Operators",
        "total_operands": "Total_Operands",
        "TotalOperands": "Total_Operands",
        # FPGA metrics
        "flip_flop": "Flip_Flop",
        "FlipFlop": "Flip_Flop",
        "max_freq": "Max_Freq",
        "MaxFreq": "Max_Freq",
    }

    def __init__(self):
        self.settings = get_settings()

    def normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize column names to standard format."""
        df = df.copy()

        # Apply column mappings
        df.columns = [self.COLUMN_MAPPINGS.get(col, col) for col in df.columns]

        # Strip whitespace from column names
        df.columns = df.columns.str.strip()

        return df

    def handle_missing_values(
        self,
        df: pd.DataFrame,
        strategy: str = "median",
    ) -> pd.DataFrame:
        """Handle missing values in numeric columns.

        Args:
            df: Input DataFrame
            strategy: 'median', 'mean', 'zero', or 'drop'

        Returns:
            DataFrame with missing values handled
        """
        df = df.copy()

        # Get numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        if strategy == "drop":
            df = df.dropna(subset=numeric_cols)
        elif strategy == "zero":
            df[numeric_cols] = df[numeric_cols].fillna(0)
        elif strategy == "mean":
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        elif strategy == "median":
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        logger.info(f"Handled missing values with strategy: {strategy}")
        return df

    def remove_duplicates(
        self,
        df: pd.DataFrame,
        subset: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        """Remove duplicate rows.

        Args:
            df: Input DataFrame
            subset: Columns to consider for duplicates (default: all)

        Returns:
            DataFrame with duplicates removed
        """
        initial_count = len(df)
        df = df.drop_duplicates(subset=subset)
        removed = initial_count - len(df)

        if removed > 0:
            logger.info(f"Removed {removed} duplicate rows")

        return df

    def remove_outliers(
        self,
        df: pd.DataFrame,
        columns: Optional[list[str]] = None,
        method: str = "iqr",
        threshold: float = 1.5,
    ) -> pd.DataFrame:
        """Remove outliers from specified columns.

        Args:
            df: Input DataFrame
            columns: Columns to check (default: target columns)
            method: 'iqr' or 'zscore'
            threshold: IQR multiplier or z-score threshold

        Returns:
            DataFrame with outliers removed
        """
        df = df.copy()
        contract = self.settings.data_contract

        # Default to all target columns present in the DataFrame
        if columns is None:
            columns = [c for c in contract.all_target_columns if c in df.columns]

        initial_count = len(df)

        for col in columns:
            if col not in df.columns:
                continue

            if method == "iqr":
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - threshold * iqr
                upper = q3 + threshold * iqr
                df = df[(df[col] >= lower) & (df[col] <= upper)]

            elif method == "zscore":
                mean = df[col].mean()
                std = df[col].std()
                z_scores = (df[col] - mean) / std
                df = df[np.abs(z_scores) < threshold]

        removed = initial_count - len(df)
        if removed > 0:
            logger.info(f"Removed {removed} outlier rows using {method} method")

        return df

    def coerce_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Coerce columns to appropriate data types."""
        df = df.copy()
        contract = self.settings.data_contract

        # Metadata columns to string
        for col in contract.metadata_columns:
            if col in df.columns:
                df[col] = df[col].astype(str)

        # Numeric columns to float
        numeric_cols = (
            contract.halstead_columns
            + contract.structure_columns
            + contract.all_target_columns
        )

        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        return df

    def clean(
        self,
        df: pd.DataFrame,
        isa: Optional[ISAType] = None,
        remove_outliers: bool = True,
        outlier_threshold: float = 3.0,
    ) -> pd.DataFrame:
        """Apply full cleaning pipeline.

        Args:
            df: Input DataFrame
            isa: ISA type for context-specific cleaning
            remove_outliers: Whether to remove outliers
            outlier_threshold: Z-score threshold for outlier removal

        Returns:
            Cleaned DataFrame
        """
        logger.info(f"Starting cleaning pipeline for {len(df)} rows")

        # Step 1: Normalize column names
        df = self.normalize_columns(df)

        # Step 2: Coerce data types
        df = self.coerce_types(df)

        # Step 3: Remove duplicates
        df = self.remove_duplicates(df)

        # Step 4: Handle missing values
        df = self.handle_missing_values(df, strategy="median")

        # Step 5: Remove outliers (optional)
        if remove_outliers:
            df = self.remove_outliers(df, method="zscore", threshold=outlier_threshold)

        logger.info(f"Cleaning complete: {len(df)} rows remaining")
        return df

    def split_features_target(
        self,
        df: pd.DataFrame,
        target: TargetType,
        isa: ISAType,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Split DataFrame into features and a single target column.

        Removes ALL target columns (both SW and HW) from the feature set,
        not just the one being predicted. This ensures that no target
        leaks into the features.

        For SW ISAs the HW target columns are also excluded (and vice
        versa) since they should not appear as features either.

        Args:
            df: Input DataFrame.
            target: The single target to predict.
            isa: ISA type (determines valid targets and feature set).

        Returns:
            Tuple of (features DataFrame, target Series).

        Raises:
            ValueError: If the target is not valid for the given ISA.
        """
        if not validate_target_for_isa(isa, target):
            valid = [t.value for t in get_targets_for_isa(isa)]
            raise ValueError(
                f"Target '{target.value}' is not valid for ISA '{isa.value}'. "
                f"Valid targets: {valid}"
            )

        contract = self.settings.data_contract

        # Exclude metadata + ALL target columns (both SW and HW)
        all_target_cols = get_all_target_columns()
        exclude_cols = set(contract.metadata_columns) | set(all_target_cols)

        feature_cols = [c for c in df.columns if c not in exclude_cols]

        # Drop rows where target is NaN (critical for training)
        valid_mask = ~df[target.value].isna()
        n_before = len(df)
        n_dropped = (~valid_mask).sum()

        features_df = df.loc[valid_mask, feature_cols].copy()
        target_series = df.loc[valid_mask, target.value].copy()

        # Features must be numeric (models cannot ingest strings). Some ISA
        # datasets carry string values in descriptor columns (e.g. 'Cache' on
        # riscv, input-range descriptors on artix7): coerce them to numeric,
        # turning unparseable values into NaN (imputed downstream).
        object_cols = [c for c in features_df.columns
                       if features_df[c].dtype == object]
        if object_cols:
            logger.warning(
                f"Coercing non-numeric feature columns to numeric "
                f"(unparseable values -> NaN): {object_cols}"
            )
            features_df[object_cols] = features_df[object_cols].apply(
                pd.to_numeric, errors="coerce"
            )

        logger.info(
            f"Split: {len(feature_cols)} features, target='{target.value}', "
            f"ISA={isa.value} ({len(features_df)} rows)"
        )
        if n_dropped > 0:
            logger.warning(
                f"Dropped {n_dropped}/{n_before} rows with NaN in target '{target.value}'"
            )
        return features_df, target_series

    def split_features_targets(
        self,
        df: pd.DataFrame,
        targets: list[TargetType],
        isa: Optional[ISAType] = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split DataFrame into features and target columns (legacy API).

        Excludes ALL target columns (both SW and HW) from the feature
        set regardless of which targets are requested.

        Args:
            df: Input DataFrame.
            targets: List of target columns.
            isa: ISA type for context.

        Returns:
            Tuple of (features DataFrame, targets DataFrame).
        """
        contract = self.settings.data_contract
        target_cols = [t.value for t in targets if t.value in df.columns]

        # Exclude metadata + ALL target columns to prevent leakage
        all_target_cols = get_all_target_columns()
        exclude_cols = set(contract.metadata_columns) | set(all_target_cols)

        feature_cols = [c for c in df.columns if c not in exclude_cols]

        features_df = df[feature_cols].copy()
        targets_df = df[target_cols].copy()

        return features_df, targets_df
