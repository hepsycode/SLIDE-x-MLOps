"""Model Registry for SLIDE-x-ML training service."""

import logging
from datetime import datetime
from typing import Any, Optional

import mlflow
from mlflow.tracking import MlflowClient

from config.settings import ISAType, TargetType, get_settings

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Manage model versioning and promotion with MLflow."""

    # Model stages
    STAGE_NONE = "None"
    STAGE_STAGING = "Staging"
    STAGE_PRODUCTION = "Production"
    STAGE_ARCHIVED = "Archived"

    def __init__(self):
        self.settings = get_settings()
        mlflow.set_tracking_uri(self.settings.mlflow.tracking_uri)
        self.client = MlflowClient()

    def _get_model_name(self, isa: ISAType, target: TargetType) -> str:
        """Generate model name from ISA and target.

        Args:
            isa: ISA type
            target: Target type

        Returns:
            Model name string
        """
        return f"slidex-{isa.value}-{target.value}"

    def register_model(
        self,
        run_id: str,
        isa: ISAType,
        target: TargetType,
        description: Optional[str] = None,
    ) -> str:
        """Register a model from an MLflow run.

        Args:
            run_id: MLflow run ID
            isa: ISA type
            target: Target type
            description: Optional model description

        Returns:
            Model version number
        """
        model_name = self._get_model_name(isa, target)
        model_uri = f"runs:/{run_id}/model"

        # Register model
        result = mlflow.register_model(model_uri, model_name)

        # Add description if provided
        if description:
            self.client.update_model_version(
                name=model_name,
                version=result.version,
                description=description,
            )

        logger.info(f"Registered model {model_name} version {result.version}")
        return result.version

    def promote_model(
        self,
        isa: ISAType,
        target: TargetType,
        version: str,
        stage: str,
        archive_existing: bool = True,
    ) -> None:
        """Promote a model version to a new stage.

        Args:
            isa: ISA type
            target: Target type
            version: Model version to promote
            stage: Target stage (Staging, Production)
            archive_existing: Whether to archive existing models in target stage
        """
        model_name = self._get_model_name(isa, target)

        if archive_existing:
            # Archive existing models in target stage
            existing = self.get_models_by_stage(isa, target, stage)
            for existing_version in existing:
                self.client.transition_model_version_stage(
                    name=model_name,
                    version=existing_version,
                    stage=self.STAGE_ARCHIVED,
                )
                logger.info(
                    f"Archived model {model_name} version {existing_version}"
                )

        # Promote the specified version
        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage=stage,
        )

        logger.info(f"Promoted model {model_name} version {version} to {stage}")

    def get_latest_version(
        self,
        isa: ISAType,
        target: TargetType,
        stage: Optional[str] = None,
    ) -> Optional[str]:
        """Get the latest model version.

        Args:
            isa: ISA type
            target: Target type
            stage: Filter by stage (optional)

        Returns:
            Latest version number, or None
        """
        model_name = self._get_model_name(isa, target)

        try:
            if stage:
                versions = self.client.get_latest_versions(model_name, stages=[stage])
            else:
                versions = self.client.get_latest_versions(model_name)

            if versions:
                return versions[0].version
            return None

        except mlflow.exceptions.MlflowException:
            logger.warning(f"Model {model_name} not found")
            return None

    def get_models_by_stage(
        self,
        isa: ISAType,
        target: TargetType,
        stage: str,
    ) -> list[str]:
        """Get all model versions in a specific stage.

        Args:
            isa: ISA type
            target: Target type
            stage: Stage to filter by

        Returns:
            List of version numbers
        """
        model_name = self._get_model_name(isa, target)

        try:
            versions = self.client.get_latest_versions(model_name, stages=[stage])
            return [v.version for v in versions]
        except mlflow.exceptions.MlflowException:
            return []

    def load_model(
        self,
        isa: ISAType,
        target: TargetType,
        version: Optional[str] = None,
        stage: Optional[str] = None,
    ) -> Any:
        """Load a model from the registry.

        Args:
            isa: ISA type
            target: Target type
            version: Specific version (optional)
            stage: Load from stage (optional, default: Production)

        Returns:
            Loaded model
        """
        model_name = self._get_model_name(isa, target)

        if version:
            model_uri = f"models:/{model_name}/{version}"
        elif stage:
            model_uri = f"models:/{model_name}/{stage}"
        else:
            model_uri = f"models:/{model_name}/{self.STAGE_PRODUCTION}"

        logger.info(f"Loading model from {model_uri}")
        return mlflow.sklearn.load_model(model_uri)

    def get_model_info(
        self,
        isa: ISAType,
        target: TargetType,
        version: str,
    ) -> Optional[dict]:
        """Get model version metadata.

        Args:
            isa: ISA type
            target: Target type
            version: Model version

        Returns:
            Model metadata dict, or None
        """
        model_name = self._get_model_name(isa, target)

        try:
            mv = self.client.get_model_version(model_name, version)
            return {
                "name": mv.name,
                "version": mv.version,
                "stage": mv.current_stage,
                "status": mv.status,
                "source": mv.source,
                "run_id": mv.run_id,
                "description": mv.description,
                "creation_timestamp": datetime.fromtimestamp(
                    mv.creation_timestamp / 1000
                ).isoformat(),
            }
        except mlflow.exceptions.MlflowException:
            return None

    def list_all_models(self) -> list[dict]:
        """List all registered models.

        Returns:
            List of model metadata dicts
        """
        models = []
        for rm in self.client.search_registered_models():
            model_info = {
                "name": rm.name,
                "latest_versions": [],
            }
            for v in rm.latest_versions:
                model_info["latest_versions"].append({
                    "version": v.version,
                    "stage": v.current_stage,
                    "status": v.status,
                })
            models.append(model_info)
        return models

    def delete_model_version(
        self,
        isa: ISAType,
        target: TargetType,
        version: str,
    ) -> None:
        """Delete a model version.

        Args:
            isa: ISA type
            target: Target type
            version: Version to delete
        """
        model_name = self._get_model_name(isa, target)

        # First archive, then delete
        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage=self.STAGE_ARCHIVED,
        )
        self.client.delete_model_version(name=model_name, version=version)

        logger.info(f"Deleted model {model_name} version {version}")

    def compare_versions(
        self,
        isa: ISAType,
        target: TargetType,
        version1: str,
        version2: str,
    ) -> dict:
        """Compare metrics between two model versions.

        Args:
            isa: ISA type
            target: Target type
            version1: First version
            version2: Second version

        Returns:
            Comparison dict with metrics from both versions
        """
        model_name = self._get_model_name(isa, target)

        def get_metrics(version: str) -> dict:
            mv = self.client.get_model_version(model_name, version)
            run = self.client.get_run(mv.run_id)
            return run.data.metrics

        metrics1 = get_metrics(version1)
        metrics2 = get_metrics(version2)

        return {
            "version1": version1,
            "version2": version2,
            "metrics1": metrics1,
            "metrics2": metrics2,
            "comparison": {
                k: {
                    "v1": metrics1.get(k),
                    "v2": metrics2.get(k),
                    "diff": (metrics2.get(k, 0) - metrics1.get(k, 0))
                    if metrics1.get(k) and metrics2.get(k)
                    else None,
                }
                for k in set(metrics1.keys()) | set(metrics2.keys())
            },
        }
