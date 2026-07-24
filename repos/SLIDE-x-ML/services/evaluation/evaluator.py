"""Model Evaluator for SLIDE-x-ML evaluation service."""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    explained_variance_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)

from config.settings import ISAType, TargetType, get_settings
from services.training.registry import ModelRegistry

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Result of model evaluation."""

    model_name: str
    model_version: str
    isa: str
    target: str
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    metrics: dict[str, float] = field(default_factory=dict)
    predictions: Optional[np.ndarray] = None
    residuals: Optional[np.ndarray] = None
    percentile_errors: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "isa": self.isa,
            "target": self.target,
            "timestamp": self.timestamp,
            "metrics": self.metrics,
            "percentile_errors": self.percentile_errors,
        }


class ModelEvaluator:
    """Evaluate trained models on test and ground truth data."""

    def __init__(self):
        self.settings = get_settings()
        self.registry = ModelRegistry()

    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> dict[str, float]:
        """Compute comprehensive evaluation metrics.

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            Dict of metric names to values
        """
        metrics = {
            "mae": mean_absolute_error(y_true, y_pred),
            "mse": mean_squared_error(y_true, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
            "r2": r2_score(y_true, y_pred),
            "mape": mean_absolute_percentage_error(y_true, y_pred),
            "explained_variance": explained_variance_score(y_true, y_pred),
        }

        # Add additional statistics
        residuals = y_true - y_pred
        metrics["mean_residual"] = float(np.mean(residuals))
        metrics["std_residual"] = float(np.std(residuals))
        metrics["max_abs_error"] = float(np.max(np.abs(residuals)))

        return metrics

    def compute_percentile_errors(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        percentiles: list[int] = [50, 90, 95, 99],
    ) -> dict[str, float]:
        """Compute error at various percentiles.

        Args:
            y_true: True values
            y_pred: Predicted values
            percentiles: Percentile levels to compute

        Returns:
            Dict of percentile names to error values
        """
        abs_errors = np.abs(y_true - y_pred)

        return {
            f"p{p}_error": float(np.percentile(abs_errors, p))
            for p in percentiles
        }

    def evaluate_model(
        self,
        model: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        isa: ISAType,
        target: TargetType,
        model_version: str = "unknown",
    ) -> EvaluationResult:
        """Evaluate a model on test data.

        Args:
            model: Trained model
            X_test: Test features
            y_test: Test targets
            isa: ISA type
            target: Target type
            model_version: Model version string

        Returns:
            EvaluationResult with all metrics
        """
        logger.info(f"Evaluating model for {isa.value}/{target.value}")

        # Generate predictions
        y_pred = model.predict(X_test)
        y_true = y_test.values

        # Compute metrics
        metrics = self.compute_metrics(y_true, y_pred)
        percentile_errors = self.compute_percentile_errors(y_true, y_pred)

        # Compute residuals
        residuals = y_true - y_pred

        result = EvaluationResult(
            model_name=f"slidex-{isa.value}-{target.value}",
            model_version=model_version,
            isa=isa.value,
            target=target.value,
            metrics=metrics,
            predictions=y_pred,
            residuals=residuals,
            percentile_errors=percentile_errors,
        )

        logger.info(
            f"Evaluation complete: MAE={metrics['mae']:.4f}, "
            f"R2={metrics['r2']:.4f}, MAPE={metrics['mape']:.2%}"
        )

        return result

    def evaluate_from_registry(
        self,
        isa: ISAType,
        target: TargetType,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        version: Optional[str] = None,
        stage: str = "Production",
    ) -> EvaluationResult:
        """Load and evaluate a model from the registry.

        Args:
            isa: ISA type
            target: Target type
            X_test: Test features
            y_test: Test targets
            version: Specific version (optional)
            stage: Model stage to load from

        Returns:
            EvaluationResult
        """
        # Load model
        model = self.registry.load_model(isa, target, version=version, stage=stage)

        # Get version info
        if version is None:
            version = self.registry.get_latest_version(isa, target, stage=stage)

        return self.evaluate_model(
            model=model,
            X_test=X_test,
            y_test=y_test,
            isa=isa,
            target=target,
            model_version=version or "unknown",
        )

    def evaluate_ground_truth(
        self,
        isa: ISAType,
        target: TargetType,
        gt_features: pd.DataFrame,
        gt_targets: pd.Series,
        version: Optional[str] = None,
    ) -> EvaluationResult:
        """Evaluate production model against ground truth data.

        Args:
            isa: ISA type
            target: Target type
            gt_features: Ground truth features
            gt_targets: Ground truth targets
            version: Model version (optional)

        Returns:
            EvaluationResult for ground truth
        """
        logger.info(f"Evaluating against ground truth for {isa.value}/{target.value}")

        return self.evaluate_from_registry(
            isa=isa,
            target=target,
            X_test=gt_features,
            y_test=gt_targets,
            version=version,
            stage="Production",
        )

    def compare_evaluations(
        self,
        eval1: EvaluationResult,
        eval2: EvaluationResult,
    ) -> dict:
        """Compare two evaluation results.

        Args:
            eval1: First evaluation
            eval2: Second evaluation

        Returns:
            Comparison dict
        """
        comparison = {
            "eval1": eval1.to_dict(),
            "eval2": eval2.to_dict(),
            "metric_comparison": {},
        }

        for metric in eval1.metrics:
            v1 = eval1.metrics[metric]
            v2 = eval2.metrics.get(metric)

            if v2 is not None:
                diff = v2 - v1
                pct_change = (diff / v1 * 100) if v1 != 0 else 0

                comparison["metric_comparison"][metric] = {
                    "value1": v1,
                    "value2": v2,
                    "difference": diff,
                    "pct_change": pct_change,
                }

        return comparison

    def detect_regression(
        self,
        baseline: EvaluationResult,
        current: EvaluationResult,
        threshold_pct: float = 10.0,
    ) -> dict:
        """Detect performance regression.

        Args:
            baseline: Baseline evaluation
            current: Current evaluation
            threshold_pct: Percentage threshold for regression

        Returns:
            Regression detection result
        """
        regressions = []

        # Check key metrics (lower is better for these)
        lower_better = ["mae", "mse", "rmse", "mape"]
        for metric in lower_better:
            baseline_val = baseline.metrics.get(metric)
            current_val = current.metrics.get(metric)

            if baseline_val and current_val:
                pct_change = (current_val - baseline_val) / baseline_val * 100
                if pct_change > threshold_pct:
                    regressions.append({
                        "metric": metric,
                        "baseline": baseline_val,
                        "current": current_val,
                        "pct_change": pct_change,
                    })

        # Check higher-is-better metrics
        higher_better = ["r2", "explained_variance"]
        for metric in higher_better:
            baseline_val = baseline.metrics.get(metric)
            current_val = current.metrics.get(metric)

            if baseline_val and current_val:
                pct_change = (baseline_val - current_val) / baseline_val * 100
                if pct_change > threshold_pct:
                    regressions.append({
                        "metric": metric,
                        "baseline": baseline_val,
                        "current": current_val,
                        "pct_change": -pct_change,
                    })

        return {
            "has_regression": len(regressions) > 0,
            "regressions": regressions,
            "threshold_pct": threshold_pct,
        }
