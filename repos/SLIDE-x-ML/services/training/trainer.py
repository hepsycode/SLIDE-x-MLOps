"""AutoML Trainer for SLIDE-x-ML training service.

Supports 35+ regression model types organized by category:
- Linear Models (13 variants)
- Support Vector Machines (3)
- Nearest Neighbors (2)
- Decision Trees (2)
- Ensemble Bagging (3)
- Ensemble Boosting (6 including XGBoost, LightGBM, CatBoost)
- Ensemble Stacking/Voting (2)
- Gaussian Processes (1)
- Neural Networks (1)
- GLM (3)
- Bayesian (1)
- Kernel Methods (1)
"""

import logging
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import mlflow
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.metrics import (
    explained_variance_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from config.settings import (
    ISAType,
    MODEL_CATEGORIES,
    ModelCategory,
    ModelType,
    TargetType,
    get_settings,
)

logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*ill-conditioned.*", category=Warning)


@dataclass
class TrainingResult:
    """Result of model training."""

    model_type: str
    target: str
    isa: str
    metrics: dict[str, float]
    cv_scores: list[float]
    cv_mean: float
    cv_std: float
    training_time: float
    mlflow_run_id: Optional[str] = None
    model: Any = None
    feature_importance: Optional[dict[str, float]] = None
    feature_names: Optional[list[str]] = None
    hyperparameters: Optional[dict[str, Any]] = None


def _build_model(
    model_type: ModelType,
    random_state: int = 42,
    custom_params: Optional[dict[str, Any]] = None,
) -> Any:
    """Build a model instance from ModelType enum.

    Args:
        model_type: The model type to build.
        random_state: Random seed for reproducibility.
        custom_params: Custom hyperparameters to override defaults.

    Returns:
        Configured model instance (or Pipeline for composite models).
    """
    params = custom_params or {}
    # --- Linear Models ---
    if model_type == ModelType.LINEAR_REGRESSION:
        from sklearn.linear_model import LinearRegression
        return LinearRegression(**params)

    elif model_type == ModelType.RIDGE:
        from sklearn.linear_model import Ridge
        default_params = {"alpha": 1.0, "random_state": random_state}
        default_params.update(params)
        return Ridge(**default_params)

    elif model_type == ModelType.LASSO:
        from sklearn.linear_model import Lasso
        default_params = {"alpha": 1.0, "random_state": random_state}
        default_params.update(params)
        return Lasso(**default_params)

    elif model_type == ModelType.ELASTIC_NET:
        from sklearn.linear_model import ElasticNet
        default_params = {"alpha": 1.0, "l1_ratio": 0.5, "random_state": random_state}
        default_params.update(params)
        return ElasticNet(**default_params)

    elif model_type == ModelType.BAYESIAN_RIDGE:
        from sklearn.linear_model import BayesianRidge
        return BayesianRidge()

    elif model_type == ModelType.LARS:
        from sklearn.linear_model import Lars
        return Lars(random_state=random_state)

    elif model_type == ModelType.HUBER:
        from sklearn.linear_model import HuberRegressor
        return HuberRegressor()

    elif model_type == ModelType.QUANTILE:
        from sklearn.linear_model import QuantileRegressor
        return QuantileRegressor(alpha=0.0, solver="highs")

    elif model_type == ModelType.THEIL_SEN:
        from sklearn.linear_model import TheilSenRegressor
        return TheilSenRegressor(random_state=random_state)

    elif model_type == ModelType.RANSAC:
        from sklearn.linear_model import RANSACRegressor
        return RANSACRegressor(random_state=random_state)

    elif model_type == ModelType.PASSIVE_AGGRESSIVE:
        from sklearn.linear_model import PassiveAggressiveRegressor
        return PassiveAggressiveRegressor(random_state=random_state)

    elif model_type == ModelType.SGD:
        from sklearn.linear_model import SGDRegressor
        return Pipeline([
            ("scaler", StandardScaler()),
            ("sgd", SGDRegressor(random_state=random_state)),
        ])

    elif model_type == ModelType.POLYNOMIAL:
        from sklearn.linear_model import LinearRegression
        return Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("lr", LinearRegression()),
        ])

    # --- Support Vector Machines ---
    elif model_type == ModelType.SVR:
        from sklearn.svm import SVR
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svr", SVR(kernel="rbf", C=1.0)),
        ])

    elif model_type == ModelType.LINEAR_SVR:
        from sklearn.svm import LinearSVR
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svr", LinearSVR(random_state=random_state, max_iter=10000)),
        ])

    elif model_type == ModelType.NU_SVR:
        from sklearn.svm import NuSVR
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svr", NuSVR(kernel="rbf")),
        ])

    # --- Nearest Neighbors ---
    elif model_type == ModelType.KNN:
        from sklearn.neighbors import KNeighborsRegressor
        return KNeighborsRegressor(n_neighbors=5, weights="distance")

    elif model_type == ModelType.RADIUS_NEIGHBORS:
        from sklearn.neighbors import RadiusNeighborsRegressor
        return RadiusNeighborsRegressor(weights="distance")

    # --- Decision Trees ---
    elif model_type == ModelType.DECISION_TREE:
        from sklearn.tree import DecisionTreeRegressor
        return DecisionTreeRegressor(max_depth=20, random_state=random_state)

    elif model_type == ModelType.EXTRA_TREE:
        from sklearn.tree import ExtraTreeRegressor
        return ExtraTreeRegressor(max_depth=20, random_state=random_state)

    # --- Ensemble: Bagging ---
    elif model_type == ModelType.RANDOM_FOREST:
        from sklearn.ensemble import RandomForestRegressor
        default_params = {
            "n_estimators": 100, "max_depth": 20, "n_jobs": -1, "random_state": random_state
        }
        default_params.update(params)
        return RandomForestRegressor(**default_params)

    elif model_type == ModelType.EXTRA_TREES:
        from sklearn.ensemble import ExtraTreesRegressor
        default_params = {
            "n_estimators": 100, "max_depth": 20, "n_jobs": -1, "random_state": random_state
        }
        default_params.update(params)
        return ExtraTreesRegressor(**default_params)

    elif model_type == ModelType.BAGGING:
        from sklearn.ensemble import BaggingRegressor
        default_params = {"n_estimators": 50, "n_jobs": -1, "random_state": random_state}
        default_params.update(params)
        return BaggingRegressor(**default_params)

    # --- Ensemble: Boosting ---
    elif model_type == ModelType.GRADIENT_BOOSTING:
        from sklearn.ensemble import GradientBoostingRegressor
        default_params = {
            "n_estimators": 100, "max_depth": 5, "learning_rate": 0.1,
            "random_state": random_state,
        }
        default_params.update(params)
        return GradientBoostingRegressor(**default_params)

    elif model_type == ModelType.ADABOOST:
        from sklearn.ensemble import AdaBoostRegressor
        default_params = {
            "n_estimators": 100, "learning_rate": 0.1, "random_state": random_state
        }
        default_params.update(params)
        return AdaBoostRegressor(**default_params)

    elif model_type == ModelType.HIST_GRADIENT_BOOSTING:
        from sklearn.ensemble import HistGradientBoostingRegressor
        default_params = {
            "max_iter": 200, "max_depth": 10, "learning_rate": 0.1,
            "random_state": random_state,
        }
        default_params.update(params)
        return HistGradientBoostingRegressor(**default_params)

    elif model_type == ModelType.XGBOOST:
        from xgboost import XGBRegressor
        default_params = {
            "n_estimators": 100, "max_depth": 6, "learning_rate": 0.1,
            "n_jobs": -1, "random_state": random_state, "verbosity": 0,
        }
        default_params.update(params)
        return XGBRegressor(**default_params)

    elif model_type == ModelType.LIGHTGBM:
        from lightgbm import LGBMRegressor
        default_params = {
            "n_estimators": 100, "max_depth": 10, "learning_rate": 0.1,
            "n_jobs": -1, "random_state": random_state, "verbose": -1,
        }
        default_params.update(params)
        return LGBMRegressor(**default_params)

    elif model_type == ModelType.CATBOOST:
        from catboost import CatBoostRegressor
        default_params = {
            "iterations": 100, "depth": 6, "learning_rate": 0.1,
            "random_seed": random_state, "verbose": 0,
        }
        default_params.update(params)
        return CatBoostRegressor(**default_params)

    # --- Ensemble: Stacking & Voting ---
    elif model_type == ModelType.STACKING:
        from sklearn.ensemble import (
            GradientBoostingRegressor,
            RandomForestRegressor,
            StackingRegressor,
        )
        from sklearn.linear_model import Ridge
        return StackingRegressor(
            estimators=[
                ("rf", RandomForestRegressor(n_estimators=50, random_state=random_state)),
                ("gb", GradientBoostingRegressor(n_estimators=50, random_state=random_state)),
            ],
            final_estimator=Ridge(),
            n_jobs=-1,
        )

    elif model_type == ModelType.VOTING:
        from sklearn.ensemble import (
            GradientBoostingRegressor,
            RandomForestRegressor,
            VotingRegressor,
        )
        return VotingRegressor(
            estimators=[
                ("rf", RandomForestRegressor(n_estimators=50, random_state=random_state)),
                ("gb", GradientBoostingRegressor(n_estimators=50, random_state=random_state)),
            ],
            n_jobs=-1,
        )

    # --- Gaussian Processes ---
    elif model_type == ModelType.GAUSSIAN_PROCESS:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel
        return GaussianProcessRegressor(
            kernel=ConstantKernel() * RBF(),
            random_state=random_state, normalize_y=True,
        )

    # --- Neural Networks ---
    elif model_type == ModelType.MLP:
        from sklearn.neural_network import MLPRegressor
        return Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPRegressor(
                hidden_layer_sizes=(128, 64, 32),
                max_iter=500, early_stopping=True,
                random_state=random_state,
            )),
        ])

    # --- GLM ---
    elif model_type == ModelType.GAMMA:
        from sklearn.linear_model import GammaRegressor
        return GammaRegressor(alpha=1.0)

    elif model_type == ModelType.POISSON:
        from sklearn.linear_model import PoissonRegressor
        return PoissonRegressor(alpha=1.0)

    elif model_type == ModelType.TWEEDIE:
        from sklearn.linear_model import TweedieRegressor
        return TweedieRegressor(power=1.5, alpha=1.0)

    # --- Bayesian ---
    elif model_type == ModelType.ARD:
        from sklearn.linear_model import ARDRegression
        return ARDRegression()

    # --- Kernel Methods ---
    elif model_type == ModelType.KERNEL_RIDGE:
        from sklearn.kernel_ridge import KernelRidge
        return KernelRidge(kernel="rbf", alpha=1.0)

    else:
        raise ValueError(f"Unknown model type: {model_type}")


class AutoMLTrainer:
    """Train and compare multiple model types for SLIDE-x prediction."""

    # Models that handle NaN natively — no imputation needed
    _NAN_NATIVE_MODELS = {
        ModelType.XGBOOST,
        ModelType.LIGHTGBM,
        ModelType.CATBOOST,
        ModelType.HIST_GRADIENT_BOOSTING,
    }

    def __init__(self):
        self.settings = get_settings()
        self._setup_mlflow()

    def _setup_mlflow(self) -> None:
        """Configure MLflow tracking."""
        mlflow.set_tracking_uri(self.settings.mlflow.tracking_uri)
        mlflow.set_experiment(self.settings.mlflow.experiment_name)

    def _compute_rel(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute REL (reliability) metric.

        REL measures how well predictions preserve the ordering of actual values.
        For all pairs (i, j), we check if (pred_i > pred_j) == (actual_i > actual_j).

        Uses Kendall's tau (O(n log n) algorithm) instead of brute-force O(n²) pair counting.
        REL = (tau + 1) / 2, mapping tau's [-1, 1] range to [0, 1].

        Returns:
            Fraction of pairs where ordering agrees (0.0 to 1.0).
        """
        n = len(y_true)
        if n < 2:
            return 1.0

        tau, _ = stats.kendalltau(y_true, y_pred)

        if np.isnan(tau):
            return 0.5

        return (tau + 1.0) / 2.0

    def _compute_r2_pvalue(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute p-value for R² score using F-test.

        Tests the null hypothesis that R² = 0 (model has no predictive power).

        Returns:
            P-value (0.0 to 1.0). Lower values indicate R² is statistically significant.
        """
        n = len(y_true)
        r2 = r2_score(y_true, y_pred)

        # Degrees of freedom
        # p = number of predictors (we don't have this here, use 1 as conservative estimate)
        p = 1
        df_model = p
        df_residual = n - p - 1

        if df_residual <= 0 or r2 >= 1.0 or r2 < 0:
            return 1.0  # Cannot compute p-value

        # F-statistic: F = (R²/p) / ((1-R²)/(n-p-1))
        f_stat = (r2 / df_model) / ((1 - r2) / df_residual)

        # P-value from F-distribution
        p_value = 1.0 - stats.f.cdf(f_stat, df_model, df_residual)

        return float(p_value)

    def _compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        n_features: int = 1,
    ) -> dict[str, float]:
        """Compute regression metrics.

        Metrics include:
        - MAE, MSE, RMSE: Standard error metrics
        - R², Explained Variance: Model fit quality
        - MAPE: Mean Absolute Percentage Error
        - NRMSE (4 variants):
          * nrmse_range: RMSE / (max - min) — scale 0-1
          * nrmse_mean: RMSE / mean — scale 0-N
          * nrmspe_range: (RMSE / range) * 100 — scale 0-100%
          * nrmspe_mean: (RMSE / mean) * 100 — scale 0-N%
        - REL: Reliability (ordering agreement between predictions and actuals)
        - P-values: Statistical significance for R² and correlation

        Args:
            y_true: Actual values
            y_pred: Predicted values
            n_features: Number of features used (for p-value calculation)
        """
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)

        # Normalization factors
        y_range = np.max(y_true) - np.min(y_true)
        y_mean = np.mean(y_true)

        # NRMSE: Normalized RMSE (4 variants: by range and by mean, raw and percentage)
        nrmse_range = rmse / y_range if y_range > 0 else 0.0  # 0-1 scale
        nrmse_mean = rmse / y_mean if y_mean != 0 else 0.0    # 0-N scale
        nrmspe_range = (rmse / y_range * 100) if y_range > 0 else 0.0  # 0-100% scale
        nrmspe_mean = (rmse / y_mean * 100) if y_mean != 0 else 0.0    # 0-N% scale

        # Legacy aliases for backward compatibility
        nrmse = nrmse_range
        nrmspe = nrmspe_mean

        # REL: Reliability metric (ordering agreement)
        rel = self._compute_rel(y_true, y_pred)

        # R² and its p-value
        r2 = r2_score(y_true, y_pred)

        # Compute R² p-value with proper degrees of freedom
        n = len(y_true)
        df_model = n_features
        df_residual = n - n_features - 1

        if df_residual > 0 and 0 <= r2 < 1.0:
            f_stat = (r2 / df_model) / ((1 - r2) / df_residual)
            r2_pvalue = 1.0 - stats.f.cdf(f_stat, df_model, df_residual)
        else:
            r2_pvalue = 1.0

        # Pearson correlation and p-value
        try:
            correlation, corr_pvalue = stats.pearsonr(y_true, y_pred)
        except Exception:
            correlation = 0.0
            corr_pvalue = 1.0

        return {
            "mae": mean_absolute_error(y_true, y_pred),
            "mse": mse,
            "rmse": rmse,
            "r2": r2,
            "r2_pvalue": float(r2_pvalue),
            "mape": mean_absolute_percentage_error(y_true, y_pred),
            # Normalized RMSE metrics (4 variants)
            "nrmse_range": nrmse_range,   # RMSE / range (0-1)
            "nrmse_mean": nrmse_mean,     # RMSE / mean (0-N)
            "nrmspe_range": nrmspe_range, # (RMSE / range) * 100 (0-100%)
            "nrmspe_mean": nrmspe_mean,   # (RMSE / mean) * 100 (0-N%)
            # Legacy aliases
            "nrmse": nrmse,
            "nrmspe": nrmspe,
            "rel": rel,
            "explained_variance": explained_variance_score(y_true, y_pred),
            "correlation": float(correlation),
            "correlation_pvalue": float(corr_pvalue),
        }

    def _get_feature_importance(
        self,
        model: Any,
        feature_names: list[str],
    ) -> Optional[dict[str, float]]:
        """Extract feature importance from model if available."""
        estimator = model
        if isinstance(model, Pipeline):
            estimator = model[-1]

        if hasattr(estimator, "feature_importances_"):
            return dict(zip(feature_names, estimator.feature_importances_))
        elif hasattr(estimator, "coef_"):
            coefs = np.abs(estimator.coef_).flatten()
            if len(coefs) == len(feature_names):
                return dict(zip(feature_names, coefs))
        return None

    def _extract_hyperparameters(self, model: Any) -> dict[str, Any]:
        """Extract hyperparameters from trained model.

        Args:
            model: Trained model (can be Pipeline or estimator)

        Returns:
            Dictionary of hyperparameter names and values
        """
        hyperparams = {}

        if isinstance(model, Pipeline):
            # Extract parameters from all pipeline steps
            for step_name, step_estimator in model.steps:
                step_params = step_estimator.get_params(deep=False)
                # Prefix with step name
                for param_name, param_value in step_params.items():
                    # Skip nested objects, keep only simple types
                    if isinstance(param_value, (int, float, str, bool, type(None))):
                        hyperparams[f"{step_name}__{param_name}"] = param_value
        else:
            # Extract parameters from estimator
            params = model.get_params(deep=False)
            for param_name, param_value in params.items():
                # Skip nested objects, keep only simple types
                if isinstance(param_value, (int, float, str, bool, type(None))):
                    hyperparams[param_name] = param_value

        return hyperparams

    def train_model(
        self,
        model_type: ModelType,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        isa: Optional[ISAType] = None,
        target: Optional[TargetType] = None,
        log_to_mlflow: bool = True,
        custom_params: Optional[dict[str, Any]] = None,
    ) -> TrainingResult:
        """Train a single model."""
        logger.info(f"Training {model_type.value}...")
        start_time = datetime.now()

        model = _build_model(
            model_type,
            random_state=self.settings.training.random_state,
            custom_params=custom_params,
        )

        # Wrap non-NaN-native models with median imputer when data has NaN
        has_nan = X_train.isna().any().any()
        if has_nan and model_type not in self._NAN_NATIVE_MODELS:
            from sklearn.impute import SimpleImputer
            imputer = SimpleImputer(strategy="median")
            if isinstance(model, Pipeline):
                model.steps.insert(0, ("imputer", imputer))
            else:
                model = Pipeline([("imputer", imputer), ("model", model)])

        # Capture feature names before converting to numpy arrays
        feature_names = X_train.columns.tolist()
        n_features = len(feature_names)

        # Use numpy arrays for fit/predict to avoid:
        # - XGBoost: 'DataFrame' object has no attribute 'dtype'
        # - LightGBM/CatBoost: duplicate feature name errors
        # - sklearn: feature_names_in_ validation mismatches
        X_train_arr = X_train.values
        y_train_arr = y_train.values

        model.fit(X_train_arr, y_train_arr)
        training_time = (datetime.now() - start_time).total_seconds()

        try:
            cv_scores = cross_val_score(
                model, X_train_arr, y_train_arr,
                cv=self.settings.training.cv_folds,
                scoring="neg_mean_absolute_error",
                n_jobs=self.settings.training.n_jobs,
            )
            cv_scores = -cv_scores
        except Exception:
            cv_scores = np.array([0.0])

        if X_val is not None and y_val is not None:
            y_pred = model.predict(X_val.values)
            metrics = self._compute_metrics(y_val.values, y_pred, n_features=n_features)
        else:
            y_pred = model.predict(X_train_arr)
            metrics = self._compute_metrics(y_train_arr, y_pred, n_features=n_features)

        feature_importance = self._get_feature_importance(model, feature_names)
        hyperparameters = self._extract_hyperparameters(model)

        result = TrainingResult(
            model_type=model_type.value,
            target=target.value if target else "unknown",
            isa=isa.value if isa else "unknown",
            metrics=metrics,
            cv_scores=cv_scores.tolist(),
            cv_mean=float(cv_scores.mean()),
            cv_std=float(cv_scores.std()),
            training_time=training_time,
            model=model,
            feature_importance=feature_importance,
            feature_names=feature_names,
            hyperparameters=hyperparameters,
        )

        if log_to_mlflow:
            try:
                result.mlflow_run_id = self._log_to_mlflow(result)
            except Exception as e:
                logger.warning(f"MLflow logging failed (continuing anyway): {e}")
                result.mlflow_run_id = None

        logger.info(
            f"  {model_type.value}: MAE={metrics['mae']:.4f} "
            f"R2={metrics['r2']:.4f} CV={result.cv_mean:.4f}+/-{result.cv_std:.4f} "
            f"({training_time:.1f}s)"
        )

        return result

    def _log_to_mlflow(self, result: TrainingResult) -> str:
        """Log training run to MLflow."""
        with mlflow.start_run() as run:
            # Log basic parameters
            mlflow.log_params({
                "model_type": result.model_type,
                "isa": result.isa,
                "target": result.target,
            })

            # Log hyperparameters if available
            if result.hyperparameters:
                for key, value in result.hyperparameters.items():
                    try:
                        value_str = str(value)
                        if len(value_str) > 250:
                            value_str = value_str[:247] + "..."
                        mlflow.log_param(f"hp_{key}", value_str)
                    except Exception:
                        pass

            # Log metrics
            mlflow.log_metrics(result.metrics)
            mlflow.log_metric("cv_mae_mean", result.cv_mean)
            mlflow.log_metric("cv_mae_std", result.cv_std)
            mlflow.log_metric("training_time", result.training_time)

            # Log model artifact (may fail with newer client + older server)
            try:
                mlflow.sklearn.log_model(result.model, "model")
            except Exception:
                pass  # Model artifact optional — params & metrics already logged

            # Register model in registry
            try:
                model_uri = f"runs:/{run.info.run_id}/model"
                model_name = f"slidex-{result.isa}-{result.target}"
                mlflow.register_model(model_uri, model_name)
            except Exception:
                pass  # Registration optional

            return run.info.run_id

    def train_all_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        isa: Optional[ISAType] = None,
        target: Optional[TargetType] = None,
        model_types: Optional[list[ModelType]] = None,
        categories: Optional[list[ModelCategory]] = None,
        log_to_mlflow: bool = True,
    ) -> list[TrainingResult]:
        """Train multiple model types and return ranked results."""
        if model_types is None:
            if categories:
                model_types = []
                for cat in categories:
                    model_types.extend(MODEL_CATEGORIES.get(cat, []))
            else:
                model_types = list(ModelType)

        logger.info(f"Training {len(model_types)} models for {isa}/{target}...")

        results = []
        for model_type in model_types:
            try:
                result = self.train_model(
                    model_type=model_type,
                    X_train=X_train, y_train=y_train,
                    X_val=X_val, y_val=y_val,
                    isa=isa, target=target,
                    log_to_mlflow=log_to_mlflow,
                )
                results.append(result)
            except Exception as e:
                logger.warning(f"  {model_type.value}: FAILED ({e})")

        results.sort(key=lambda r: r.metrics["mae"])
        return results

    def select_best_model(
        self,
        results: list[TrainingResult],
        metric: str = "mae",
        save_to_bentoml: bool = True,
    ) -> TrainingResult:
        """Select the best model from training results.

        Args:
            results: List of training results
            metric: Metric to use for selection
            save_to_bentoml: Whether to save best model to BentoML

        Returns:
            Best training result
        """
        if metric in ["mae", "mse", "rmse", "mape", "nrmse", "nrmspe"]:
            best = min(results, key=lambda r: r.metrics[metric])
        else:
            best = max(results, key=lambda r: r.metrics[metric])

        logger.info(
            f"Best model: {best.model_type} "
            f"({metric}={best.metrics[metric]:.4f})"
        )

        # Save to BentoML for distribution with rich metadata
        if save_to_bentoml and best.model is not None:
            try:
                from services.serving import BentoMLModelManager

                # Convert string ISA/target back to enums for BentoML
                isa_enum = ISAType(best.isa) if isinstance(best.isa, str) else best.isa
                target_enum = TargetType(best.target) if isinstance(best.target, str) else best.target

                bento_manager = BentoMLModelManager()
                bento_tag = bento_manager.save_model(
                    model=best.model,
                    isa=isa_enum,
                    target=target_enum,
                    metrics=best.metrics,
                    feature_names=best.feature_names,
                    feature_importance=best.feature_importance,
                    hyperparameters=best.hyperparameters,
                    metadata={
                        "model_type": best.model_type,
                        "cv_mae_mean": best.cv_mean,
                        "cv_mae_std": best.cv_std,
                        "cv_scores": best.cv_scores,
                        "training_time": best.training_time,
                        "mlflow_run_id": best.mlflow_run_id,
                    },
                )
                logger.info(f"✓ Saved best model to BentoML: {bento_tag}")
                logger.info(f"  Model type: {best.model_type}")
                logger.info(f"  Features: {len(best.feature_names) if best.feature_names else 0}")
                logger.info(f"  Performance: MAE={best.metrics['mae']:.4f}, R²={best.metrics['r2']:.4f}, REL={best.metrics['rel']:.4f}")
                if best.metrics.get('r2_pvalue') is not None:
                    logger.info(f"  R² p-value: {best.metrics['r2_pvalue']:.6f}")

            except Exception as e:
                logger.warning(f"Failed to save to BentoML: {e}")

        return best

    def compare_models(self, results: list[TrainingResult]) -> pd.DataFrame:
        """Create comparison DataFrame of all results."""
        records = []
        for r in results:
            records.append({
                "model": r.model_type,
                "isa": r.isa,
                "target": r.target,
                "mae": r.metrics["mae"],
                "rmse": r.metrics["rmse"],
                "r2": r.metrics["r2"],
                "r2_pvalue": r.metrics.get("r2_pvalue", None),
                "mape": r.metrics["mape"],
                "nrmse_range": r.metrics.get("nrmse_range", None),
                "nrmse_mean": r.metrics.get("nrmse_mean", None),
                "nrmspe_range": r.metrics.get("nrmspe_range", None),
                "nrmspe_mean": r.metrics.get("nrmspe_mean", None),
                "nrmse": r.metrics.get("nrmse", None),  # legacy alias
                "nrmspe": r.metrics.get("nrmspe", None),  # legacy alias
                "rel": r.metrics.get("rel", None),
                "correlation": r.metrics.get("correlation", None),
                "correlation_pvalue": r.metrics.get("correlation_pvalue", None),
                "cv_mae_mean": r.cv_mean,
                "cv_mae_std": r.cv_std,
                "training_time": r.training_time,
            })
        return pd.DataFrame(records).sort_values("mae")

    def load_models_config(self, config_path: Path, profile: str = "all") -> list[dict]:
        """Load model configurations from YAML file.

        Args:
            config_path: Path to YAML configuration file.
            profile: Configuration profile to load (e.g., 'quick', 'boosting', 'all').

        Returns:
            List of model configurations with type and params.
        """
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        if profile not in config:
            raise ValueError(
                f"Profile '{profile}' not found in config. "
                f"Available profiles: {list(config.keys())}"
            )

        return config[profile]

    def train_from_config(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        isa: Optional[ISAType] = None,
        target: Optional[TargetType] = None,
        config_path: Optional[Path] = None,
        profile: str = "all",
        log_to_mlflow: bool = True,
    ) -> list[TrainingResult]:
        """Train models from configuration file.

        Args:
            X_train: Training features.
            y_train: Training target.
            X_val: Validation features (optional).
            y_val: Validation target (optional).
            isa: ISA type.
            target: Target type.
            config_path: Path to models config YAML file.
            profile: Configuration profile to use.
            log_to_mlflow: Whether to log to MLflow.

        Returns:
            List of training results.
        """
        # Special profile "full": train ALL 38 model types with default params
        if profile == "full":
            logger.info(f"Training ALL {len(ModelType)} models for {isa}/{target}...")
            return self.train_all_models(
                X_train=X_train, y_train=y_train,
                X_val=X_val, y_val=y_val,
                isa=isa, target=target,
                log_to_mlflow=log_to_mlflow,
            )

        if config_path is None:
            # Use default config file (relative to /app directory)
            config_path = Path("/app/config/models_config.yaml")

        models_config = self.load_models_config(config_path, profile)

        logger.info(
            f"Training {len(models_config)} models from config profile '{profile}' "
            f"for {isa}/{target}..."
        )

        results = []
        for i, model_config in enumerate(models_config, 1):
            model_type_str = model_config["model_type"]
            custom_params = model_config.get("params", {})

            try:
                model_type = ModelType(model_type_str)
            except ValueError:
                logger.warning(f"Unknown model type: {model_type_str}, skipping...")
                continue

            logger.info(f"[{i}/{len(models_config)}] Training {model_type.value}...")

            try:
                result = self.train_model(
                    model_type=model_type,
                    X_train=X_train, y_train=y_train,
                    X_val=X_val, y_val=y_val,
                    isa=isa, target=target,
                    log_to_mlflow=log_to_mlflow,
                    custom_params=custom_params,
                )
                results.append(result)

            except Exception as e:
                logger.warning(f"  {model_type_str}: FAILED ({type(e).__name__}: {e})")

        results.sort(key=lambda r: r.metrics["mae"])
        return results
