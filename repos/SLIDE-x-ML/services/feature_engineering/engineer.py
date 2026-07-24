"""Feature Engineer for SLIDE-x-ML feature engineering service."""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import ISAType, get_settings

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Compute derived features from SLIDE-x datasets."""

    def __init__(self):
        self.settings = get_settings()

    def compute_halstead_derived(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute derived Halstead metrics.

        Args:
            df: Input DataFrame with base Halstead columns

        Returns:
            DataFrame with additional Halstead-derived features
        """
        df = df.copy()

        # Vocabulary = n1 + n2 (Distinct_Operators + Distinct_Operands)
        if "Distinct_Operators" in df.columns and "Distinct_Operands" in df.columns:
            if "Vocabulary" not in df.columns:
                df["Vocabulary"] = df["Distinct_Operators"] + df["Distinct_Operands"]

        # Program Length = N1 + N2 (Total_Operators + Total_Operands)
        if "Total_Operators" in df.columns and "Total_Operands" in df.columns:
            if "Program_Length" not in df.columns:
                df["Program_Length"] = df["Total_Operators"] + df["Total_Operands"]

            # Operator ratio
            df["operator_ratio"] = df["Total_Operators"] / (
                df["Total_Operands"] + 1
            )

        # Volume = N * log2(n) where N = Program_Length, n = Vocabulary
        if "Program_Length" in df.columns and "Vocabulary" in df.columns:
            df["computed_volume"] = df["Program_Length"] * np.log2(
                df["Vocabulary"].clip(lower=1)
            )

        # Difficulty = (n1 / 2) * (N2 / n2)
        if all(
            c in df.columns
            for c in ["Distinct_Operators", "Total_Operands", "Distinct_Operands"]
        ):
            df["computed_difficulty"] = (
                df["Distinct_Operators"]
                / 2
                * df["Total_Operands"]
                / df["Distinct_Operands"].clip(lower=1)
            )

        return df

    def compute_complexity_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute complexity-related ratio features.

        Args:
            df: Input DataFrame with structure metrics

        Returns:
            DataFrame with complexity ratios
        """
        df = df.copy()

        # Cyclomatic complexity density
        if "Cyclomatic_Complexity" in df.columns and "Sloc" in df.columns:
            df["complexity_density"] = df["Cyclomatic_Complexity"] / df["Sloc"].clip(
                lower=1
            )

        # Decision density
        if "Decision_Point" in df.columns and "Sloc" in df.columns:
            df["decision_density"] = df["Decision_Point"] / df["Sloc"].clip(lower=1)

        # Function call density
        if "Function_Calls" in df.columns and "Sloc" in df.columns:
            df["function_call_density"] = df["Function_Calls"] / df["Sloc"].clip(
                lower=1
            )

        # Pointer dereferencing ratio
        if "Pointer_Dereferencing" in df.columns and "Sloc" in df.columns:
            df["pointer_density"] = df["Pointer_Dereferencing"] / df["Sloc"].clip(
                lower=1
            )

        # Global variables ratio
        if "Global_Variables" in df.columns and "Declarators" in df.columns:
            df["global_var_ratio"] = df["Global_Variables"] / df["Declarators"].clip(
                lower=1
            )

        return df

    def compute_operator_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute operator-related derived features.

        Args:
            df: Input DataFrame with operator columns

        Returns:
            DataFrame with operator-derived features
        """
        df = df.copy()

        # Arithmetic operator columns
        arith_cols = [
            c
            for c in df.columns
            if any(op in c.lower() for op in ["add", "sub", "mul", "div", "mod"])
        ]

        if arith_cols:
            df["total_arithmetic_ops"] = df[arith_cols].sum(axis=1)

        # Comparison operator columns
        comp_cols = [
            c
            for c in df.columns
            if any(op in c.lower() for op in ["eq", "ne", "lt", "gt", "le", "ge"])
        ]

        if comp_cols:
            df["total_comparison_ops"] = df[comp_cols].sum(axis=1)

        # Logical operator columns
        logic_cols = [
            c
            for c in df.columns
            if any(op in c.lower() for op in ["and", "or", "not", "xor"])
        ]

        if logic_cols:
            df["total_logical_ops"] = df[logic_cols].sum(axis=1)

        # Bitwise operator columns
        bitwise_cols = [
            c
            for c in df.columns
            if any(op in c.lower() for op in ["shl", "shr", "band", "bor", "bxor"])
        ]

        if bitwise_cols:
            df["total_bitwise_ops"] = df[bitwise_cols].sum(axis=1)

        return df

    def compute_control_flow_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute control flow derived features.

        Args:
            df: Input DataFrame with control flow columns

        Returns:
            DataFrame with control flow features
        """
        df = df.copy()

        # Loop-related columns
        loop_cols = [
            c for c in df.columns if any(kw in c.lower() for kw in ["for", "while", "do"])
        ]

        if loop_cols:
            df["total_loops"] = df[loop_cols].sum(axis=1)

        # Conditional columns
        cond_cols = [
            c for c in df.columns if any(kw in c.lower() for kw in ["if", "switch", "case"])
        ]

        if cond_cols:
            df["total_conditionals"] = df[cond_cols].sum(axis=1)

        # Nesting complexity
        if "Max_Nesting_Level" in df.columns and "Cyclomatic_Complexity" in df.columns:
            df["nesting_complexity"] = (
                df["Max_Nesting_Level"] * df["Cyclomatic_Complexity"]
            )

        return df

    def compute_type_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute type declaration derived features.

        Args:
            df: Input DataFrame with type columns

        Returns:
            DataFrame with type-derived features
        """
        df = df.copy()

        # Integer types
        int_cols = [
            c
            for c in df.columns
            if any(kw in c.lower() for kw in ["int", "short", "long", "char"])
            and "float" not in c.lower()
            and "double" not in c.lower()
        ]

        if int_cols:
            df["total_int_types"] = df[int_cols].sum(axis=1)

        # Float types
        float_cols = [
            c for c in df.columns if any(kw in c.lower() for kw in ["float", "double"])
        ]

        if float_cols:
            df["total_float_types"] = df[float_cols].sum(axis=1)

        # Pointer vs array ratio
        if "Ptr_Declarators" in df.columns and "Array_Declarators" in df.columns:
            df["ptr_array_ratio"] = df["Ptr_Declarators"] / (
                df["Array_Declarators"] + 1
            )

        return df

    def compute_all_features(
        self,
        df: pd.DataFrame,
        isa: Optional[ISAType] = None,
    ) -> pd.DataFrame:
        """Compute all derived features.

        Args:
            df: Input DataFrame
            isa: ISA type for context-specific features

        Returns:
            DataFrame with all derived features
        """
        logger.info(f"Computing derived features for {len(df)} rows")

        # Apply all feature computations
        df = self.compute_halstead_derived(df)
        df = self.compute_complexity_ratios(df)
        df = self.compute_operator_features(df)
        df = self.compute_control_flow_features(df)
        df = self.compute_type_features(df)

        # Replace infinities with NaN, then fill NUMERIC columns only. A
        # blanket df.fillna(0) also touches object/id columns that mix
        # strings and NaN (e.g. artix7's ID_VAL): injecting int 0 into a
        # str column makes it truly mixed-type, which pyarrow's parquet
        # writer rejects downstream ("Expected bytes, got a 'int' object").
        df = df.replace([np.inf, -np.inf], np.nan)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(0)

        logger.info(f"Feature engineering complete: {len(df.columns)} total columns")
        return df

    def get_feature_groups(self, df: pd.DataFrame) -> dict[str, list[str]]:
        """Get column names grouped by feature type.

        Args:
            df: DataFrame with features

        Returns:
            Dict mapping group names to column lists
        """
        contract = self.settings.data_contract

        groups = {
            "metadata": [c for c in contract.metadata_columns if c in df.columns],
            "halstead": [c for c in contract.halstead_columns if c in df.columns],
            "structure": [c for c in contract.structure_columns if c in df.columns],
            "sw_targets": [c for c in contract.sw_target_columns if c in df.columns],
            "fpga": [c for c in contract.fpga_columns if c in df.columns],
            "derived": [
                c
                for c in df.columns
                if c
                not in contract.metadata_columns
                + contract.halstead_columns
                + contract.structure_columns
                + contract.sw_target_columns
                + contract.fpga_columns
            ],
        }

        return groups
