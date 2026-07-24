"""Feature Selector for SLIDE-x-ML feature engineering service.

Supports multiple selection strategies:
- Correlation-based ranking
- Random Forest importance
- Mutual Information
- Combined (weighted ensemble)
- Cumulative importance threshold
- Correlated feature pruning
- PCA dimensionality reduction
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler

from config.settings import get_settings

logger = logging.getLogger(__name__)


class FeatureSelector:
    """Select important features for SLIDE-x models."""

    def __init__(self):
        self.settings = get_settings()

    # -----------------------------------------------------------------
    # Importance computation methods
    # -----------------------------------------------------------------

    def compute_correlation_importance(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> pd.Series:
        """Feature importance based on absolute correlation with target."""
        correlations = X.corrwith(y).abs()
        return correlations.sort_values(ascending=False)

    def compute_random_forest_importance(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        n_estimators: int = 100,
    ) -> pd.Series:
        """Feature importance using Random Forest permutation."""
        rf = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=self.settings.training.random_state,
            n_jobs=-1,
        )
        rf.fit(X, y)
        importance = pd.Series(rf.feature_importances_, index=X.columns)
        return importance.sort_values(ascending=False)

    def compute_mutual_information(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> pd.Series:
        """Feature importance using mutual information."""
        mi_scores = mutual_info_regression(
            X, y,
            random_state=self.settings.training.random_state,
            n_neighbors=5,
        )
        importance = pd.Series(mi_scores, index=X.columns)
        return importance.sort_values(ascending=False)

    def compute_combined_importance(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        weights: Optional[dict[str, float]] = None,
    ) -> pd.Series:
        """Combined importance from multiple methods (weighted ensemble)."""
        weights = weights or {"correlation": 0.2, "rf": 0.5, "mi": 0.3}

        corr_imp = self.compute_correlation_importance(X, y)
        rf_imp = self.compute_random_forest_importance(X, y)
        mi_imp = self.compute_mutual_information(X, y)

        def normalize(s: pd.Series) -> pd.Series:
            r = s.max() - s.min()
            return (s - s.min()) / (r + 1e-10)

        combined = (
            weights["correlation"] * normalize(corr_imp)
            + weights["rf"] * normalize(rf_imp)
            + weights["mi"] * normalize(mi_imp)
        )
        return combined.sort_values(ascending=False)

    # -----------------------------------------------------------------
    # Selection strategies
    # -----------------------------------------------------------------

    def select_features_by_threshold(
        self,
        importance: pd.Series,
        threshold: Optional[float] = None,
    ) -> list[str]:
        """Select features above importance threshold."""
        threshold = threshold or self.settings.training.importance_threshold
        selected = importance[importance >= threshold].index.tolist()
        logger.info(f"Selected {len(selected)} features (threshold={threshold})")
        return selected

    def select_top_k_features(
        self,
        importance: pd.Series,
        k: int,
    ) -> list[str]:
        """Select top-k features by importance."""
        selected = importance.nlargest(k).index.tolist()
        logger.info(f"Selected top {k} features")
        return selected

    def select_features_cumulative(
        self,
        importance: pd.Series,
        cumulative_threshold: float = 0.95,
    ) -> list[str]:
        """Select features until cumulative importance reaches threshold."""
        normalized = importance / importance.sum()
        sorted_imp = normalized.sort_values(ascending=False)
        cumsum = sorted_imp.cumsum()
        selected = cumsum[cumsum <= cumulative_threshold].index.tolist()
        if not selected:
            selected = [sorted_imp.index[0]]
        logger.info(
            f"Selected {len(selected)} features for "
            f"{cumulative_threshold:.0%} cumulative importance"
        )
        return selected

    # -----------------------------------------------------------------
    # Pruning and dimensionality reduction
    # -----------------------------------------------------------------

    def prune_correlated_features(
        self,
        X: pd.DataFrame,
        threshold: Optional[float] = None,
    ) -> list[str]:
        """Remove highly correlated features (pruning).

        Keeps the first feature in each correlated pair and drops
        the second. This reduces multicollinearity.

        Args:
            X: Feature DataFrame.
            threshold: Correlation threshold (default from settings).

        Returns:
            List of features to keep.
        """
        threshold = threshold or self.settings.training.pruning_correlation_threshold
        corr_matrix = X.corr().abs()
        upper = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
        remaining = [c for c in X.columns if c not in to_drop]

        logger.info(
            f"Pruning: removed {len(to_drop)} correlated features "
            f"(threshold={threshold}), {len(remaining)} remaining"
        )
        return remaining

    def apply_pca(
        self,
        X: pd.DataFrame,
        variance_threshold: Optional[float] = None,
        n_components: Optional[int] = None,
    ) -> tuple[pd.DataFrame, PCA, StandardScaler]:
        """Apply PCA dimensionality reduction.

        Args:
            X: Feature DataFrame.
            variance_threshold: Cumulative variance to preserve (e.g. 0.95).
            n_components: Fixed number of components (overrides threshold).

        Returns:
            Tuple of (transformed DataFrame, fitted PCA, fitted scaler).
        """
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        if n_components:
            pca = PCA(n_components=n_components, random_state=self.settings.training.random_state)
        else:
            threshold = variance_threshold or self.settings.training.pca_variance_threshold
            pca = PCA(n_components=threshold, random_state=self.settings.training.random_state)

        X_pca = pca.fit_transform(X_scaled)

        n = X_pca.shape[1]
        columns = [f"PC{i+1}" for i in range(n)]
        df_pca = pd.DataFrame(X_pca, columns=columns, index=X.index)

        logger.info(
            f"PCA: {X.shape[1]} features -> {n} components "
            f"({pca.explained_variance_ratio_.sum():.2%} variance explained)"
        )

        return df_pca, pca, scaler

    # -----------------------------------------------------------------
    # Main selection entry point
    # -----------------------------------------------------------------

    def select_features(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        method: str = "combined",
        threshold: Optional[float] = None,
        k: Optional[int] = None,
        prune_correlated: bool = True,
        correlation_threshold: Optional[float] = None,
        apply_pca: bool = False,
        pca_variance: Optional[float] = None,
    ) -> tuple[list[str], pd.Series]:
        """Select features using specified method and options.

        Args:
            X: Feature DataFrame.
            y: Target Series.
            method: 'correlation', 'rf', 'mi', or 'combined'.
            threshold: Importance threshold (overrides k).
            k: Number of features to select.
            prune_correlated: Whether to prune correlated features first.
            correlation_threshold: Threshold for correlation pruning.
            apply_pca: Whether to apply PCA after selection.
            pca_variance: Variance threshold for PCA.

        Returns:
            Tuple of (selected feature names, importance scores).
        """
        logger.info(f"Feature selection using '{method}' method")

        # Step 1: Prune correlated features
        if prune_correlated:
            features_to_consider = self.prune_correlated_features(
                X, threshold=correlation_threshold
            )
            X = X[features_to_consider]

        # Step 2: Compute importance
        if method == "correlation":
            importance = self.compute_correlation_importance(X, y)
        elif method == "rf":
            importance = self.compute_random_forest_importance(X, y)
        elif method == "mi":
            importance = self.compute_mutual_information(X, y)
        elif method == "combined":
            importance = self.compute_combined_importance(X, y)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Step 3: Select features
        if threshold is not None:
            selected = self.select_features_by_threshold(importance, threshold)
        elif k is not None:
            selected = self.select_top_k_features(importance, k)
        else:
            selected = self.select_features_by_threshold(importance)

        return selected, importance
