"""Model evaluation module for SLIDE-x."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error,
)

from slidex.config import get_settings, ISA, TargetType
from slidex.data.loaders import MinioLoader, PostgresLoader
from slidex.models.registry import ModelRegistry

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Result of model evaluation."""
    isa: ISA
    model_version: int
    metrics: dict[str, float]
    predictions: pd.DataFrame
    ground_truth_comparison: Optional[dict] = None


class ModelEvaluator:
    """Handles model evaluation and ground truth comparison."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self.minio = MinioLoader(self.settings)
        self.postgres = PostgresLoader(self.settings)
        self.registry = ModelRegistry(self.settings)

    def evaluate_model(
        self,
        model: Any,
        X_test: pd.DataFrame,
        y_test: pd.DataFrame,
        targets: list[TargetType],
    ) -> dict[str, float]:
        """Evaluate model on test data.

        Args:
            model: Trained model
            X_test: Test features
            y_test: Test targets
            targets: List of target types

        Returns:
            Dictionary of metrics
        """
        predictions = model.predict(X_test)

        # Ensure 2D
        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)

        metrics = {}

        for i, target in enumerate(targets):
            col = y_test.columns[i] if i < len(y_test.columns) else y_test.columns[0]
            y_true = y_test[col].values
            y_pred = predictions[:, i] if predictions.shape[1] > i else predictions[:, 0]

            prefix = target.value

            metrics[f"{prefix}_mae"] = mean_absolute_error(y_true, y_pred)
            metrics[f"{prefix}_rmse"] = np.sqrt(mean_squared_error(y_true, y_pred))
            metrics[f"{prefix}_r2"] = r2_score(y_true, y_pred)
            metrics[f"{prefix}_mape"] = mean_absolute_percentage_error(y_true, y_pred) * 100

            # Additional metrics
            metrics[f"{prefix}_max_error"] = np.max(np.abs(y_true - y_pred))
            metrics[f"{prefix}_median_ae"] = np.median(np.abs(y_true - y_pred))

        return metrics

    def evaluate_on_ground_truth(
        self,
        isa: ISA,
        model_version: Optional[int] = None,
        gt_version: str = "latest",
    ) -> EvaluationResult:
        """Evaluate model against ground truth data.

        Args:
            isa: ISA type
            model_version: Model version to evaluate (None = production)
            gt_version: Ground truth version

        Returns:
            EvaluationResult with metrics and comparisons
        """
        # Load model
        model = self.registry.load_model(isa, version=model_version)
        version = model_version or self.registry.get_production_version(isa)

        # Get ground truth from PostgreSQL
        with self.postgres.cursor() as cur:
            cur.execute(
                """
                SELECT minio_path FROM data.ground_truth
                WHERE isa = %s
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (isa.value,),
            )
            result = cur.fetchone()

        if not result:
            raise ValueError(f"No ground truth found for {isa.value}")

        # Parse MinIO path
        minio_path = result["minio_path"]
        parts = minio_path.split("/", 1)
        bucket = parts[0]
        path = parts[1] if len(parts) > 1 else ""

        # Load ground truth data
        gt_df = self.minio.download_dataframe(bucket, path, format="parquet")

        # Prepare features (exclude target columns)
        from slidex.data.cleaning import TARGET_COLUMN_MAPPINGS

        target_cols = []
        for target_type in TargetType:
            for name in TARGET_COLUMN_MAPPINGS.get(target_type, []):
                if name in gt_df.columns:
                    target_cols.append(name)
                    break

        feature_cols = [c for c in gt_df.columns if c not in target_cols and gt_df[c].dtype in ['int64', 'float64']]

        X = gt_df[feature_cols]
        y = gt_df[[c for c in target_cols if c in gt_df.columns]]

        # Make predictions
        predictions = model.predict(X)
        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)

        pred_df = pd.DataFrame(
            predictions,
            columns=y.columns[:predictions.shape[1]],
            index=y.index,
        )

        # Calculate metrics
        targets = [TargetType.CLOCK_CYCLES]  # Default target
        metrics = {}
        for i, col in enumerate(y.columns):
            y_true = y[col].values
            y_pred = pred_df.iloc[:, i].values if i < pred_df.shape[1] else pred_df.iloc[:, 0].values

            metrics[f"{col}_mae"] = mean_absolute_error(y_true, y_pred)
            metrics[f"{col}_rmse"] = np.sqrt(mean_squared_error(y_true, y_pred))
            metrics[f"{col}_r2"] = r2_score(y_true, y_pred)
            metrics[f"{col}_mape"] = mean_absolute_percentage_error(y_true, y_pred) * 100

        # Ground truth comparison details
        gt_comparison = {
            "gt_samples": len(gt_df),
            "feature_count": len(feature_cols),
            "target_columns": list(y.columns),
        }

        logger.info(
            f"Evaluated {isa.value} v{version} on GT: "
            f"MAE={metrics.get('clock_cycles_mae', 'N/A')}"
        )

        return EvaluationResult(
            isa=isa,
            model_version=version,
            metrics=metrics,
            predictions=pred_df,
            ground_truth_comparison=gt_comparison,
        )

    def batch_evaluate(
        self,
        isas: list[ISA] = None,
    ) -> dict[ISA, EvaluationResult]:
        """Evaluate all ISA models on their ground truth.

        Args:
            isas: List of ISAs to evaluate (None = all)

        Returns:
            Dictionary mapping ISA to EvaluationResult
        """
        isas = isas or list(ISA)
        results = {}

        for isa in isas:
            try:
                result = self.evaluate_on_ground_truth(isa)
                results[isa] = result
            except Exception as e:
                logger.warning(f"Could not evaluate {isa.value}: {e}")

        return results

    def generate_report(
        self,
        evaluation_results: dict[ISA, EvaluationResult],
    ) -> pd.DataFrame:
        """Generate summary report from evaluation results.

        Returns:
            DataFrame with metrics for each ISA
        """
        rows = []

        for isa, result in evaluation_results.items():
            row = {
                "isa": isa.value,
                "model_version": result.model_version,
            }
            row.update(result.metrics)
            rows.append(row)

        return pd.DataFrame(rows)
