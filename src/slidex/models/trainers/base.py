"""Base trainer interface for SLIDE-x models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

from slidex.config import ISA, ModelType, TargetType


@dataclass
class TrainingConfig:
    """Configuration for a training run."""
    isa: ISA
    model_type: ModelType
    targets: list[TargetType]
    feature_columns: list[str]
    hyperparameters: dict = field(default_factory=dict)
    test_size: float = 0.2
    val_size: float = 0.1
    random_state: int = 42
    cv_folds: int = 5
    n_jobs: int = -1


@dataclass
class TrainingResult:
    """Result of a training run."""
    isa: ISA
    model_type: ModelType
    targets: list[TargetType]
    mlflow_run_id: str
    mlflow_model_version: Optional[int]
    metrics: dict[str, float]
    feature_importance: dict[str, float]
    training_duration_seconds: float
    train_samples: int
    test_samples: int
    hyperparameters: dict


class BaseTrainer(ABC):
    """Abstract base class for model trainers."""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.model: Any = None
        self.is_fitted: bool = False

    @abstractmethod
    def create_model(self) -> Any:
        """Create the model instance with configured hyperparameters."""
        pass

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.DataFrame,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.DataFrame] = None,
    ) -> None:
        """Fit the model on training data."""
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Make predictions on new data."""
        pass

    @abstractmethod
    def get_feature_importance(self) -> dict[str, float]:
        """Get feature importance scores."""
        pass

    def prepare_data(
        self,
        df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Prepare features (X) and targets (y) from DataFrame.

        Args:
            df: Input DataFrame with features and target columns

        Returns:
            Tuple of (X, y) DataFrames
        """
        from slidex.data.cleaning import TARGET_COLUMN_MAPPINGS

        # Get target column names
        target_cols = []
        for target_type in self.config.targets:
            possible_names = TARGET_COLUMN_MAPPINGS.get(target_type, [])
            for name in possible_names:
                if name in df.columns:
                    target_cols.append(name)
                    break
                # Try snake_case version
                snake_name = name.lower().replace(' ', '_')
                if snake_name in df.columns:
                    target_cols.append(snake_name)
                    break

        if not target_cols:
            raise ValueError(f"No target columns found for {self.config.targets}")

        # Get feature columns
        feature_cols = self.config.feature_columns
        if not feature_cols:
            # Use all numeric columns except targets
            numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
            feature_cols = [c for c in numeric_cols if c not in target_cols]

        X = df[feature_cols].copy()
        y = df[target_cols].copy()

        return X, y
