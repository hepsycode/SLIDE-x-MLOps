"""Incremental Training Service for SLIDE-x-ML.

Supports training models with historical data + new data for continuous improvement.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from config.settings import ISAType, TargetType, get_settings
from services.ingestion import DataLoader
from services.training import AutoMLTrainer
from services.training.trainer import TrainingResult
from services.validation import DataCleaner

logger = logging.getLogger(__name__)


class IncrementalTrainer:
    """Handle incremental model training with historical + new data."""

    def __init__(self):
        self.settings = get_settings()
        self.loader = DataLoader()
        self.trainer = AutoMLTrainer()
        self.cleaner = DataCleaner()

    def merge_datasets(
        self,
        historical_datasets: list[str],
        new_dataset: str,
        isa: ISAType,
    ) -> pd.DataFrame:
        """Merge historical and new datasets.

        Args:
            historical_datasets: List of historical dataset paths in MinIO
            new_dataset: Path to new dataset in MinIO
            isa: ISA type

        Returns:
            Merged DataFrame
        """
        logger.info(f"Merging {len(historical_datasets)} historical datasets with new data")

        all_dfs = []

        # Load historical datasets
        for dataset_path in historical_datasets:
            try:
                df = self.loader.load_parquet(dataset_path)
                all_dfs.append(df)
                logger.info(f"  Loaded historical: {dataset_path} ({len(df)} rows)")
            except Exception as e:
                logger.warning(f"  Failed to load {dataset_path}: {e}")

        # Load new dataset
        try:
            df_new = self.loader.load_parquet(new_dataset)
            all_dfs.append(df_new)
            logger.info(f"  Loaded new: {new_dataset} ({len(df_new)} rows)")
        except Exception as e:
            raise RuntimeError(f"Failed to load new dataset {new_dataset}: {e}")

        # Merge all datasets
        if not all_dfs:
            raise ValueError("No datasets to merge")

        df_merged = pd.concat(all_dfs, ignore_index=True)

        # Remove duplicates
        initial_rows = len(df_merged)
        df_merged = df_merged.drop_duplicates()
        final_rows = len(df_merged)

        if initial_rows != final_rows:
            logger.info(f"  Removed {initial_rows - final_rows} duplicate rows")

        logger.info(f"Merged dataset: {final_rows} total rows")

        return df_merged

    def get_historical_datasets(
        self,
        isa: ISAType,
        stage: str = "features",
        max_datasets: Optional[int] = None,
    ) -> list[str]:
        """Get list of historical datasets for ISA.

        Args:
            isa: ISA type
            stage: Dataset stage (features, splits, etc.)
            max_datasets: Maximum number of datasets to retrieve

        Returns:
            List of dataset paths
        """
        datasets = self.loader.list_datasets(isa=isa, stage=stage)

        # Sort by timestamp (most recent first)
        datasets.sort(key=lambda d: d.get("last_modified", ""), reverse=True)

        if max_datasets:
            datasets = datasets[:max_datasets]

        paths = [d["object_path"] for d in datasets]

        logger.info(f"Found {len(paths)} historical datasets for {isa.value}/{stage}")

        return paths

    def train_incremental(
        self,
        isa: ISAType,
        target: TargetType,
        new_dataset_path: str,
        historical_datasets: Optional[list[str]] = None,
        max_historical: int = 5,
        config_path: Optional[Path] = None,
        profile: str = "all",
        version: str = "latest",
    ) -> list[TrainingResult]:
        """Train models incrementally with historical + new data.

        Args:
            isa: ISA type
            target: Target type
            new_dataset_path: Path to new dataset in MinIO
            historical_datasets: Explicit list of historical datasets (optional)
            max_historical: Maximum number of historical datasets to use
            config_path: Path to models config YAML
            profile: Training profile
            version: Dataset version tag

        Returns:
            List of training results
        """
        logger.info("=" * 80)
        logger.info("Incremental Training Pipeline")
        logger.info("=" * 80)
        logger.info(f"ISA: {isa.value}")
        logger.info(f"Target: {target.value}")
        logger.info(f"New dataset: {new_dataset_path}")

        # Get historical datasets if not provided
        if historical_datasets is None:
            historical_datasets = self.get_historical_datasets(
                isa=isa,
                stage="features",
                max_datasets=max_historical,
            )
            # Exclude the new dataset from historical if it's already in the list
            historical_datasets = [d for d in historical_datasets if d != new_dataset_path]

        # Merge datasets
        df_merged = self.merge_datasets(
            historical_datasets=historical_datasets,
            new_dataset=new_dataset_path,
            isa=isa,
        )

        # Clean merged dataset
        logger.info("Cleaning merged dataset...")
        df_cleaned = self.cleaner.clean(df_merged, isa=isa)

        # Split features and target
        X, y = self.cleaner.split_features_target(df_cleaned, target, isa)

        logger.info(f"Training data shape: X={X.shape}, y={y.shape}")

        # Perform train/val split
        from sklearn.model_selection import train_test_split

        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=0.15,
            random_state=self.settings.training.random_state,
        )

        logger.info(f"Train: {len(X_train)} samples, Val: {len(X_val)} samples")

        # Train models
        logger.info(f"Training with profile: {profile}")

        results = self.trainer.train_from_config(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            isa=isa,
            target=target,
            config_path=config_path,
            profile=profile,
            log_to_mlflow=True,
        )

        logger.info("=" * 80)
        logger.info(f"Incremental training completed: {len(results)} models trained")
        logger.info("=" * 80)

        # Print results summary
        for r in results[:5]:  # Top 5 models
            logger.info(
                f"  {r.model_type:20} MAE={r.metrics['mae']:.4f}  "
                f"R2={r.metrics['r2']:.4f}  NRMSE={r.metrics['nrmse']:.4f}"
            )

        return results

    def should_retrain(
        self,
        isa: ISAType,
        target: TargetType,
        new_dataset_path: str,
        performance_threshold: float = 0.10,
    ) -> tuple[bool, dict[str, Any]]:
        """Determine if model should be retrained based on performance degradation.

        Args:
            isa: ISA type
            target: Target type
            new_dataset_path: Path to new dataset for evaluation
            performance_threshold: Degradation threshold (default 10%)

        Returns:
            Tuple of (should_retrain: bool, metrics: dict)
        """
        logger.info(f"Checking if retraining is needed for {isa.value}/{target.value}")

        try:
            # Load production model
            from services.training.registry import ModelRegistry

            registry = ModelRegistry()
            model = registry.load_model(isa, target, stage="Production")

            # Load new dataset
            df_new = self.loader.load_parquet(new_dataset_path)

            # Clean and split
            df_cleaned = self.cleaner.clean(df_new, isa=isa)
            X_test, y_test = self.cleaner.split_features_target(df_cleaned, target, isa)

            # Evaluate model on new data
            y_pred = model.predict(X_test)

            # Compute metrics
            from sklearn.metrics import mean_absolute_error, r2_score

            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)

            # Get baseline performance from MLflow
            baseline_metrics = registry.get_model_info(isa, target)
            baseline_mae = baseline_metrics.get("metrics", {}).get("mae", float("inf"))
            baseline_r2 = baseline_metrics.get("metrics", {}).get("r2", 0)

            # Calculate degradation
            mae_degradation = (mae - baseline_mae) / baseline_mae if baseline_mae > 0 else 0
            r2_degradation = (baseline_r2 - r2) / baseline_r2 if baseline_r2 > 0 else 0

            # Determine if retraining is needed
            should_retrain = (
                mae_degradation > performance_threshold or r2_degradation > performance_threshold
            )

            metrics = {
                "current_mae": mae,
                "current_r2": r2,
                "baseline_mae": baseline_mae,
                "baseline_r2": baseline_r2,
                "mae_degradation_pct": mae_degradation * 100,
                "r2_degradation_pct": r2_degradation * 100,
                "threshold_pct": performance_threshold * 100,
                "should_retrain": should_retrain,
            }

            if should_retrain:
                logger.warning(
                    f"Model degradation detected! "
                    f"MAE: {mae_degradation*100:.2f}%, R²: {r2_degradation*100:.2f}% "
                    f"(threshold: {performance_threshold*100:.2f}%)"
                )
            else:
                logger.info(
                    f"Model performance is acceptable. "
                    f"MAE: {mae_degradation*100:.2f}%, R²: {r2_degradation*100:.2f}%"
                )

            return should_retrain, metrics

        except Exception as e:
            logger.error(f"Failed to check retraining: {e}")
            return True, {"error": str(e)}  # Retrain on error to be safe
