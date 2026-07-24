"""Feature selection module for SLIDE-x."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import (
    SelectKBest,
    f_regression,
    mutual_info_regression,
)

from slidex.config import get_settings, ISA, TargetType
from slidex.data.loaders import PostgresLoader

logger = logging.getLogger(__name__)


class FeatureSelector:
    """Handles feature selection for SLIDE-x models."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self.postgres = PostgresLoader(self.settings)

    def compute_correlation(
        self,
        df: pd.DataFrame,
        target_column: str,
        threshold: float = 0.1,
    ) -> dict[str, float]:
        """Compute correlation with target.

        Returns dictionary of feature -> correlation coefficient.
        """
        numeric_df = df.select_dtypes(include=[np.number])

        if target_column not in numeric_df.columns:
            raise ValueError(f"Target column '{target_column}' not found")

        correlations = numeric_df.corr()[target_column].drop(target_column)

        # Filter by threshold
        significant = correlations[correlations.abs() >= threshold]

        return significant.to_dict()

    def compute_importance_rf(
        self,
        df: pd.DataFrame,
        target_column: str,
        n_estimators: int = 100,
        random_state: int = 42,
    ) -> dict[str, float]:
        """Compute feature importance using Random Forest.

        Returns dictionary of feature -> importance score.
        """
        numeric_df = df.select_dtypes(include=[np.number])

        if target_column not in numeric_df.columns:
            raise ValueError(f"Target column '{target_column}' not found")

        X = numeric_df.drop(columns=[target_column])
        y = numeric_df[target_column]

        # Remove any remaining NaN
        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[mask]
        y = y[mask]

        if len(X) == 0:
            raise ValueError("No valid samples after removing NaN")

        rf = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
        )
        rf.fit(X, y)

        importance = dict(zip(X.columns, rf.feature_importances_))

        # Sort by importance
        importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

        return importance

    def compute_mutual_info(
        self,
        df: pd.DataFrame,
        target_column: str,
        random_state: int = 42,
    ) -> dict[str, float]:
        """Compute mutual information with target.

        Returns dictionary of feature -> MI score.
        """
        numeric_df = df.select_dtypes(include=[np.number])

        if target_column not in numeric_df.columns:
            raise ValueError(f"Target column '{target_column}' not found")

        X = numeric_df.drop(columns=[target_column])
        y = numeric_df[target_column]

        # Remove any remaining NaN
        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[mask]
        y = y[mask]

        mi_scores = mutual_info_regression(X, y, random_state=random_state)

        importance = dict(zip(X.columns, mi_scores))
        importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

        return importance

    def select_k_best(
        self,
        df: pd.DataFrame,
        target_column: str,
        k: int = 10,
        method: str = "f_regression",
    ) -> list[str]:
        """Select top-k features using statistical tests.

        Args:
            df: Input DataFrame
            target_column: Target column name
            k: Number of features to select
            method: 'f_regression' or 'mutual_info'

        Returns:
            List of selected feature names
        """
        numeric_df = df.select_dtypes(include=[np.number])

        if target_column not in numeric_df.columns:
            raise ValueError(f"Target column '{target_column}' not found")

        X = numeric_df.drop(columns=[target_column])
        y = numeric_df[target_column]

        # Remove NaN
        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[mask]
        y = y[mask]

        score_func = f_regression if method == "f_regression" else mutual_info_regression

        selector = SelectKBest(score_func=score_func, k=min(k, X.shape[1]))
        selector.fit(X, y)

        selected_mask = selector.get_support()
        selected_features = X.columns[selected_mask].tolist()

        return selected_features

    def select_by_importance(
        self,
        df: pd.DataFrame,
        target_column: str,
        threshold: float = 0.01,
        method: str = "rf",
    ) -> list[str]:
        """Select features by importance threshold.

        Args:
            df: Input DataFrame
            target_column: Target column name
            threshold: Minimum importance threshold
            method: 'rf' (Random Forest), 'mi' (Mutual Info), or 'correlation'

        Returns:
            List of selected feature names
        """
        if method == "rf":
            importance = self.compute_importance_rf(df, target_column)
        elif method == "mi":
            importance = self.compute_mutual_info(df, target_column)
        elif method == "correlation":
            importance = self.compute_correlation(df, target_column, threshold=0)
            importance = {k: abs(v) for k, v in importance.items()}
        else:
            raise ValueError(f"Unknown method: {method}")

        selected = [f for f, score in importance.items() if score >= threshold]

        return selected

    def remove_correlated_features(
        self,
        df: pd.DataFrame,
        features: list[str],
        threshold: float = 0.95,
    ) -> list[str]:
        """Remove highly correlated features, keeping the first one.

        Args:
            df: Input DataFrame
            features: List of feature names to consider
            threshold: Correlation threshold for removal

        Returns:
            Filtered list of feature names
        """
        subset = df[features].select_dtypes(include=[np.number])
        corr_matrix = subset.corr().abs()

        # Upper triangle mask
        upper = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )

        # Find features to drop
        to_drop = [
            column for column in upper.columns
            if any(upper[column] > threshold)
        ]

        selected = [f for f in features if f not in to_drop]

        if to_drop:
            logger.info(f"Removed {len(to_drop)} highly correlated features")

        return selected

    def select_features(
        self,
        df: pd.DataFrame,
        isa: ISA,
        targets: list[TargetType],
        method: str = "rf",
        k: Optional[int] = None,
        threshold: float = 0.01,
        remove_correlated: bool = True,
        correlation_threshold: float = 0.95,
    ) -> dict[TargetType, list[str]]:
        """Full feature selection pipeline for multiple targets.

        Args:
            df: Input DataFrame
            isa: ISA type
            targets: List of target types to select features for
            method: Selection method ('rf', 'mi', 'correlation', 'kbest')
            k: Number of features (for 'kbest' method)
            threshold: Importance threshold
            remove_correlated: Whether to remove correlated features
            correlation_threshold: Threshold for correlation removal

        Returns:
            Dictionary mapping TargetType to list of selected features
        """
        from slidex.data.cleaning import TARGET_COLUMN_MAPPINGS, DataCleaner

        cleaner = DataCleaner(self.settings)
        target_mapping = cleaner.identify_target_columns(df, targets)

        results = {}

        for target_type, target_col in target_mapping.items():
            logger.info(f"Selecting features for {target_type.value} ({target_col})")

            if method == "kbest" and k:
                selected = self.select_k_best(df, target_col, k=k)
            else:
                selected = self.select_by_importance(
                    df, target_col, threshold=threshold, method=method
                )

            if remove_correlated and len(selected) > 1:
                selected = self.remove_correlated_features(
                    df, selected, threshold=correlation_threshold
                )

            results[target_type] = selected

            # Register in PostgreSQL
            importance = {}
            try:
                importance = self.compute_importance_rf(df, target_col)
            except Exception:
                pass

            for feature in selected:
                score = importance.get(feature, 0.0)
                with self.postgres.cursor(commit=True) as cur:
                    cur.execute(
                        """
                        INSERT INTO features.registry
                            (isa, feature_name, importance_score, selected, category)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (isa, feature_name) DO UPDATE SET
                            importance_score = EXCLUDED.importance_score,
                            selected = EXCLUDED.selected,
                            updated_at = NOW()
                        """,
                        (isa.value, feature, score, True, "sw"),
                    )

            logger.info(
                f"Selected {len(selected)} features for {target_type.value}"
            )

        return results
