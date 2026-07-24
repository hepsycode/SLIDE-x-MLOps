"""MLflow model registry operations for SLIDE-x."""

from __future__ import annotations

import logging
from typing import Any, Optional

import mlflow
from mlflow.tracking import MlflowClient

from slidex.config import get_settings, ISA

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Handles MLflow model registry operations."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        mlflow.set_tracking_uri(self.settings.mlflow.tracking_uri)
        self._client: Optional[MlflowClient] = None

    @property
    def client(self) -> MlflowClient:
        """Lazy initialization of MLflow client."""
        if self._client is None:
            self._client = MlflowClient()
        return self._client

    def get_model_name(self, isa: ISA) -> str:
        """Get registered model name for an ISA."""
        return self.settings.mlflow.get_model_name(isa.value)

    def get_latest_version(self, isa: ISA) -> Optional[int]:
        """Get the latest model version for an ISA."""
        model_name = self.get_model_name(isa)
        try:
            versions = self.client.search_model_versions(f"name='{model_name}'")
            if versions:
                return max(int(v.version) for v in versions)
        except Exception as e:
            logger.warning(f"Error getting latest version for {model_name}: {e}")
        return None

    def get_production_version(self, isa: ISA) -> Optional[int]:
        """Get the production model version for an ISA."""
        model_name = self.get_model_name(isa)
        try:
            versions = self.client.get_latest_versions(model_name, stages=["Production"])
            if versions:
                return int(versions[0].version)
        except Exception as e:
            logger.warning(f"Error getting production version for {model_name}: {e}")
        return None

    def get_staging_version(self, isa: ISA) -> Optional[int]:
        """Get the staging model version for an ISA."""
        model_name = self.get_model_name(isa)
        try:
            versions = self.client.get_latest_versions(model_name, stages=["Staging"])
            if versions:
                return int(versions[0].version)
        except Exception as e:
            logger.warning(f"Error getting staging version for {model_name}: {e}")
        return None

    def load_model(
        self,
        isa: ISA,
        version: Optional[int] = None,
        stage: Optional[str] = None,
    ) -> Any:
        """Load a model from the registry.

        Args:
            isa: ISA type
            version: Specific version (takes precedence over stage)
            stage: Model stage ('Production', 'Staging', 'None')

        Returns:
            Loaded model object
        """
        model_name = self.get_model_name(isa)

        if version:
            model_uri = f"models:/{model_name}/{version}"
        elif stage:
            model_uri = f"models:/{model_name}/{stage}"
        else:
            # Load latest production, fallback to staging, fallback to latest
            prod_version = self.get_production_version(isa)
            if prod_version:
                model_uri = f"models:/{model_name}/{prod_version}"
            else:
                staging_version = self.get_staging_version(isa)
                if staging_version:
                    model_uri = f"models:/{model_name}/{staging_version}"
                else:
                    latest_version = self.get_latest_version(isa)
                    if latest_version:
                        model_uri = f"models:/{model_name}/{latest_version}"
                    else:
                        raise ValueError(f"No models found for {model_name}")

        logger.info(f"Loading model from {model_uri}")
        return mlflow.sklearn.load_model(model_uri)

    def get_model_metrics(
        self,
        isa: ISA,
        version: int,
    ) -> dict[str, float]:
        """Get metrics for a specific model version."""
        model_name = self.get_model_name(isa)
        try:
            mv = self.client.get_model_version(model_name, str(version))
            if mv.run_id:
                run = self.client.get_run(mv.run_id)
                return dict(run.data.metrics)
        except Exception as e:
            logger.warning(f"Error getting metrics: {e}")
        return {}

    def compare_versions(
        self,
        isa: ISA,
        version1: int,
        version2: int,
        metric: str = "test_mae",
    ) -> dict:
        """Compare two model versions."""
        metrics1 = self.get_model_metrics(isa, version1)
        metrics2 = self.get_model_metrics(isa, version2)

        return {
            "version1": version1,
            "version2": version2,
            f"version1_{metric}": metrics1.get(metric),
            f"version2_{metric}": metrics2.get(metric),
            "winner": version1 if (metrics1.get(metric, float('inf')) < metrics2.get(metric, float('inf'))) else version2,
        }

    def list_models(self) -> list[dict]:
        """List all registered models."""
        try:
            models = self.client.search_registered_models()
            return [
                {
                    "name": m.name,
                    "latest_versions": [
                        {"version": v.version, "stage": v.current_stage}
                        for v in m.latest_versions
                    ],
                }
                for m in models
            ]
        except Exception as e:
            logger.warning(f"Error listing models: {e}")
            return []

    def list_versions(self, isa: ISA) -> list[dict]:
        """List all versions for an ISA model."""
        model_name = self.get_model_name(isa)
        try:
            versions = self.client.search_model_versions(f"name='{model_name}'")
            return [
                {
                    "version": v.version,
                    "stage": v.current_stage,
                    "run_id": v.run_id,
                    "creation_timestamp": v.creation_timestamp,
                }
                for v in sorted(versions, key=lambda x: int(x.version), reverse=True)
            ]
        except Exception as e:
            logger.warning(f"Error listing versions: {e}")
            return []
