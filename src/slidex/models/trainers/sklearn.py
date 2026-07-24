"""Scikit-learn based trainers for SLIDE-x."""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

from slidex.config import get_settings, ModelType
from slidex.data.loaders import PostgresLoader
from slidex.models.trainers.base import BaseTrainer, TrainingConfig, TrainingResult

logger = logging.getLogger(__name__)


# Default hyperparameters for each model type
DEFAULT_HYPERPARAMETERS = {
    ModelType.RANDOM_FOREST: {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
    },
    ModelType.GRADIENT_BOOSTING: {
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 3,
        "min_samples_split": 2,
    },
    ModelType.LINEAR_REGRESSION: {},
    ModelType.SVR: {
        "kernel": "rbf",
        "C": 1.0,
        "epsilon": 0.1,
    },
    ModelType.KNN: {
        "n_neighbors": 5,
        "weights": "distance",
    },
    ModelType.XGBOOST: {
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 6,
    },
    ModelType.LIGHTGBM: {
        "n_estimators": 100,
        "learning_rate": 0.1,
        "num_leaves": 31,
    },
}


class SklearnTrainer(BaseTrainer):
    """Trainer for scikit-learn compatible models."""

    def __init__(self, config: TrainingConfig):
        super().__init__(config)
        self.settings = get_settings()
        self.postgres = PostgresLoader(self.settings)
        self._feature_names: list[str] = []

    def create_model(self) -> Any:
        """Create the model instance with configured hyperparameters."""
        # Merge default and custom hyperparameters
        default_params = DEFAULT_HYPERPARAMETERS.get(self.config.model_type, {})
        params = {**default_params, **self.config.hyperparameters}

        # Add common parameters
        if "random_state" not in params and self.config.model_type not in [
            ModelType.KNN, ModelType.LINEAR_REGRESSION
        ]:
            params["random_state"] = self.config.random_state

        if "n_jobs" not in params and self.config.model_type in [
            ModelType.RANDOM_FOREST, ModelType.KNN
        ]:
            params["n_jobs"] = self.config.n_jobs

        # Create base estimator
        if self.config.model_type == ModelType.RANDOM_FOREST:
            estimator = RandomForestRegressor(**params)
        elif self.config.model_type == ModelType.GRADIENT_BOOSTING:
            estimator = GradientBoostingRegressor(**params)
        elif self.config.model_type == ModelType.LINEAR_REGRESSION:
            estimator = LinearRegression(**params)
        elif self.config.model_type == ModelType.SVR:
            estimator = SVR(**params)
        elif self.config.model_type == ModelType.KNN:
            estimator = KNeighborsRegressor(**params)
        elif self.config.model_type == ModelType.XGBOOST:
            try:
                from xgboost import XGBRegressor
                estimator = XGBRegressor(**params)
            except ImportError:
                logger.warning("XGBoost not installed, using GradientBoosting")
                estimator = GradientBoostingRegressor(**params)
        elif self.config.model_type == ModelType.LIGHTGBM:
            try:
                from lightgbm import LGBMRegressor
                estimator = LGBMRegressor(**params)
            except ImportError:
                logger.warning("LightGBM not installed, using GradientBoosting")
                estimator = GradientBoostingRegressor(**params)
        else:
            raise ValueError(f"Unknown model type: {self.config.model_type}")

        # Wrap in MultiOutputRegressor if multiple targets
        if len(self.config.targets) > 1:
            return MultiOutputRegressor(estimator)

        return estimator

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.DataFrame,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.DataFrame] = None,
    ) -> None:
        """Fit the model on training data."""
        self._feature_names = list(X_train.columns)

        if self.model is None:
            self.model = self.create_model()

        # Handle single-column y
        y_fit = y_train.values.ravel() if y_train.shape[1] == 1 else y_train.values

        self.model.fit(X_train.values, y_fit)
        self.is_fitted = True

        logger.info(
            f"Fitted {self.config.model_type.value} on {len(X_train)} samples"
        )

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Make predictions on new data."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        predictions = self.model.predict(X.values)

        # Ensure 2D array
        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)

        # Create DataFrame with target column names
        target_names = [t.value for t in self.config.targets]
        return pd.DataFrame(predictions, columns=target_names, index=X.index)

    def get_feature_importance(self) -> dict[str, float]:
        """Get feature importance scores."""
        if not self.is_fitted:
            return {}

        importance = {}

        # Try to get feature_importances_ attribute
        model = self.model
        if hasattr(model, "estimators_"):
            # MultiOutputRegressor - average importances
            if hasattr(model.estimators_[0], "feature_importances_"):
                importances = np.mean(
                    [est.feature_importances_ for est in model.estimators_], axis=0
                )
                importance = dict(zip(self._feature_names, importances))
        elif hasattr(model, "feature_importances_"):
            importance = dict(zip(self._feature_names, model.feature_importances_))
        elif hasattr(model, "coef_"):
            # Linear models
            coef = model.coef_
            if coef.ndim > 1:
                coef = np.mean(np.abs(coef), axis=0)
            else:
                coef = np.abs(coef)
            importance = dict(zip(self._feature_names, coef))

        # Sort by importance
        importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
        return importance

    def train_with_mlflow(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        experiment_name: Optional[str] = None,
        run_name: Optional[str] = None,
        split_version: str = "latest",
    ) -> TrainingResult:
        """Full training pipeline with MLflow tracking.

        Args:
            train_df: Training data
            test_df: Test data
            val_df: Validation data (optional)
            experiment_name: MLflow experiment name
            run_name: MLflow run name
            split_version: Version of the data split

        Returns:
            TrainingResult with all metrics and metadata
        """
        start_time = time.time()

        # Prepare data
        X_train, y_train = self.prepare_data(train_df)
        X_test, y_test = self.prepare_data(test_df)

        X_val, y_val = None, None
        if val_df is not None:
            X_val, y_val = self.prepare_data(val_df)

        # Setup MLflow
        mlflow.set_tracking_uri(self.settings.mlflow.tracking_uri)
        experiment_name = experiment_name or f"{self.settings.mlflow.default_experiment}_{self.config.isa.value}"
        mlflow.set_experiment(experiment_name)

        run_name = run_name or f"{self.config.model_type.value}_{self.config.isa.value}"

        with mlflow.start_run(run_name=run_name) as run:
            # Log parameters
            mlflow.log_param("isa", self.config.isa.value)
            mlflow.log_param("model_type", self.config.model_type.value)
            mlflow.log_param("targets", [t.value for t in self.config.targets])
            mlflow.log_param("num_features", len(X_train.columns))
            mlflow.log_param("train_samples", len(X_train))
            mlflow.log_param("test_samples", len(X_test))
            mlflow.log_param("split_version", split_version)

            for key, value in self.config.hyperparameters.items():
                mlflow.log_param(f"hp_{key}", value)

            # Train model
            self.fit(X_train, y_train, X_val, y_val)

            # Make predictions
            train_pred = self.predict(X_train)
            test_pred = self.predict(X_test)

            # Calculate metrics
            metrics = self._calculate_metrics(y_train, train_pred, y_test, test_pred)

            for metric_name, value in metrics.items():
                mlflow.log_metric(metric_name, value)

            # Get feature importance
            feature_importance = self.get_feature_importance()
            if feature_importance:
                # Log top 20 features
                for i, (feat, imp) in enumerate(list(feature_importance.items())[:20]):
                    mlflow.log_metric(f"importance_{feat}", imp)

            # Log model
            mlflow.sklearn.log_model(
                self.model,
                artifact_path="model",
                registered_model_name=self.settings.mlflow.get_model_name(
                    self.config.isa.value
                ),
            )

            training_duration = time.time() - start_time
            mlflow.log_metric("training_duration_seconds", training_duration)

            # Get model version
            model_version = None
            try:
                from mlflow.tracking import MlflowClient
                client = MlflowClient()
                model_name = self.settings.mlflow.get_model_name(self.config.isa.value)
                versions = client.search_model_versions(f"name='{model_name}'")
                if versions:
                    model_version = max(int(v.version) for v in versions)
            except Exception as e:
                logger.warning(f"Could not get model version: {e}")

            # Register in PostgreSQL
            try:
                self.postgres.register_training_run(
                    mlflow_run_id=run.info.run_id,
                    isa=self.config.isa,
                    model_type=self.config.model_type.value,
                    targets=[t.value for t in self.config.targets],
                    split_version=split_version,
                    hyperparameters=self.config.hyperparameters,
                    metrics=metrics,
                    feature_count=len(X_train.columns),
                    train_samples=len(X_train),
                    test_samples=len(X_test),
                    training_duration=training_duration,
                )
            except Exception as e:
                logger.warning(f"Could not register in PostgreSQL: {e}")

            return TrainingResult(
                isa=self.config.isa,
                model_type=self.config.model_type,
                targets=self.config.targets,
                mlflow_run_id=run.info.run_id,
                mlflow_model_version=model_version,
                metrics=metrics,
                feature_importance=feature_importance,
                training_duration_seconds=training_duration,
                train_samples=len(X_train),
                test_samples=len(X_test),
                hyperparameters=self.config.hyperparameters,
            )

    def _calculate_metrics(
        self,
        y_train: pd.DataFrame,
        train_pred: pd.DataFrame,
        y_test: pd.DataFrame,
        test_pred: pd.DataFrame,
    ) -> dict[str, float]:
        """Calculate regression metrics for all targets."""
        from sklearn.metrics import (
            mean_absolute_error,
            mean_squared_error,
            r2_score,
        )

        metrics = {}

        for col in y_test.columns:
            prefix = col if len(y_test.columns) > 1 else ""

            # Test metrics
            y_true = y_test[col].values
            y_pred = test_pred[col].values if col in test_pred.columns else test_pred.iloc[:, 0].values

            mae = mean_absolute_error(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            r2 = r2_score(y_true, y_pred)

            # Mean Absolute Percentage Error
            mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100

            key_prefix = f"{prefix}_" if prefix else ""
            metrics[f"{key_prefix}test_mae"] = mae
            metrics[f"{key_prefix}test_rmse"] = rmse
            metrics[f"{key_prefix}test_r2"] = r2
            metrics[f"{key_prefix}test_mape"] = mape

            # Train metrics
            y_true_train = y_train[col].values
            y_pred_train = train_pred[col].values if col in train_pred.columns else train_pred.iloc[:, 0].values

            metrics[f"{key_prefix}train_mae"] = mean_absolute_error(y_true_train, y_pred_train)
            metrics[f"{key_prefix}train_r2"] = r2_score(y_true_train, y_pred_train)

        # Overall metrics if multiple targets
        if len(y_test.columns) > 1:
            metrics["avg_test_mae"] = np.mean([v for k, v in metrics.items() if "test_mae" in k])
            metrics["avg_test_r2"] = np.mean([v for k, v in metrics.items() if "test_r2" in k])

        return metrics
