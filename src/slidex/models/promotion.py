"""Model promotion module for SLIDE-x."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import mlflow
from mlflow.tracking import MlflowClient

from slidex.config import get_settings, ISA
from slidex.data.loaders import PostgresLoader
from slidex.models.registry import ModelRegistry

logger = logging.getLogger(__name__)


@dataclass
class PromotionResult:
    """Result of a model promotion."""
    isa: ISA
    model_version: int
    from_stage: str
    to_stage: str
    promoted: bool
    reason: str
    metrics: Optional[dict] = None


class ModelPromoter:
    """Handles model stage transitions."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        mlflow.set_tracking_uri(self.settings.mlflow.tracking_uri)
        self._client: Optional[MlflowClient] = None
        self.postgres = PostgresLoader(self.settings)
        self.registry = ModelRegistry(self.settings)

    @property
    def client(self) -> MlflowClient:
        """Lazy initialization of MLflow client."""
        if self._client is None:
            self._client = MlflowClient()
        return self._client

    def promote_to_staging(
        self,
        isa: ISA,
        version: Optional[int] = None,
    ) -> PromotionResult:
        """Promote model to Staging stage.

        Args:
            isa: ISA type
            version: Version to promote (None = latest)

        Returns:
            PromotionResult
        """
        model_name = self.registry.get_model_name(isa)
        version = version or self.registry.get_latest_version(isa)

        if version is None:
            return PromotionResult(
                isa=isa,
                model_version=0,
                from_stage="None",
                to_stage="None",
                promoted=False,
                reason="no_model_found",
            )

        mv = self.client.get_model_version(model_name, str(version))
        from_stage = mv.current_stage

        self.client.transition_model_version_stage(
            name=model_name,
            version=str(version),
            stage="Staging",
            archive_existing_versions=False,
        )

        logger.info(f"Promoted {model_name} v{version} to Staging")

        return PromotionResult(
            isa=isa,
            model_version=version,
            from_stage=from_stage,
            to_stage="Staging",
            promoted=True,
            reason="promoted_to_staging",
        )

    def promote_to_production(
        self,
        isa: ISA,
        version: Optional[int] = None,
        require_staging: bool = True,
        archive_existing: bool = True,
        min_metric_improvement: float = 0.0,
        metric_name: str = "test_mae",
    ) -> PromotionResult:
        """Promote model to Production stage.

        Args:
            isa: ISA type
            version: Version to promote (None = latest staging)
            require_staging: Whether to require the model to be in Staging first
            archive_existing: Whether to archive existing production versions
            min_metric_improvement: Minimum metric improvement required over current production
            metric_name: Metric to use for comparison (lower is better)

        Returns:
            PromotionResult
        """
        model_name = self.registry.get_model_name(isa)

        # Get version to promote
        if version is None:
            version = self.registry.get_staging_version(isa)
            if version is None and not require_staging:
                version = self.registry.get_latest_version(isa)

        if version is None:
            return PromotionResult(
                isa=isa,
                model_version=0,
                from_stage="None",
                to_stage="None",
                promoted=False,
                reason="no_staging_model" if require_staging else "no_model_found",
            )

        mv = self.client.get_model_version(model_name, str(version))
        from_stage = mv.current_stage

        # Check staging requirement
        if require_staging and from_stage != "Staging":
            return PromotionResult(
                isa=isa,
                model_version=version,
                from_stage=from_stage,
                to_stage=from_stage,
                promoted=False,
                reason="not_in_staging",
            )

        # Check metric improvement if current production exists
        current_prod_version = self.registry.get_production_version(isa)
        if current_prod_version and min_metric_improvement > 0:
            new_metrics = self.registry.get_model_metrics(isa, version)
            old_metrics = self.registry.get_model_metrics(isa, current_prod_version)

            new_value = new_metrics.get(metric_name, float('inf'))
            old_value = old_metrics.get(metric_name, float('inf'))

            # For error metrics, lower is better
            improvement = old_value - new_value
            if improvement < min_metric_improvement:
                return PromotionResult(
                    isa=isa,
                    model_version=version,
                    from_stage=from_stage,
                    to_stage=from_stage,
                    promoted=False,
                    reason=f"insufficient_improvement({improvement:.4f} < {min_metric_improvement})",
                    metrics={"old": old_value, "new": new_value, "improvement": improvement},
                )

        # Perform promotion
        self.client.transition_model_version_stage(
            name=model_name,
            version=str(version),
            stage="Production",
            archive_existing_versions=archive_existing,
        )

        # Register in PostgreSQL
        try:
            metrics = self.registry.get_model_metrics(isa, version)
            with self.postgres.cursor(commit=True) as cur:
                cur.execute(
                    """
                    INSERT INTO experiments.model_versions
                        (mlflow_model_version, mlflow_run_id, isa, stage, promoted_at, metrics_at_promotion)
                    VALUES (%s, %s, %s, %s, NOW(), %s)
                    ON CONFLICT (isa, mlflow_model_version) DO UPDATE SET
                        stage = EXCLUDED.stage,
                        promoted_at = EXCLUDED.promoted_at,
                        metrics_at_promotion = EXCLUDED.metrics_at_promotion
                    """,
                    (version, mv.run_id, isa.value, "Production", metrics),
                )
        except Exception as e:
            logger.warning(f"Could not register promotion in PostgreSQL: {e}")

        logger.info(f"Promoted {model_name} v{version} to Production")

        return PromotionResult(
            isa=isa,
            model_version=version,
            from_stage=from_stage,
            to_stage="Production",
            promoted=True,
            reason="promoted_to_production",
            metrics=self.registry.get_model_metrics(isa, version),
        )

    def archive_version(
        self,
        isa: ISA,
        version: int,
    ) -> PromotionResult:
        """Archive a model version.

        Args:
            isa: ISA type
            version: Version to archive

        Returns:
            PromotionResult
        """
        model_name = self.registry.get_model_name(isa)
        mv = self.client.get_model_version(model_name, str(version))
        from_stage = mv.current_stage

        self.client.transition_model_version_stage(
            name=model_name,
            version=str(version),
            stage="Archived",
            archive_existing_versions=False,
        )

        logger.info(f"Archived {model_name} v{version}")

        return PromotionResult(
            isa=isa,
            model_version=version,
            from_stage=from_stage,
            to_stage="Archived",
            promoted=True,
            reason="archived",
        )

    def auto_promote(
        self,
        isa: ISA,
        skip_staging: bool = False,
    ) -> list[PromotionResult]:
        """Automatically promote the latest model through stages.

        Args:
            isa: ISA type
            skip_staging: Whether to skip staging and go directly to production

        Returns:
            List of PromotionResults for each transition
        """
        results = []

        latest_version = self.registry.get_latest_version(isa)
        if latest_version is None:
            return results

        if skip_staging:
            result = self.promote_to_production(
                isa, version=latest_version, require_staging=False
            )
            results.append(result)
        else:
            # First to staging
            staging_result = self.promote_to_staging(isa, version=latest_version)
            results.append(staging_result)

            if staging_result.promoted:
                # Then to production
                prod_result = self.promote_to_production(isa)
                results.append(prod_result)

        return results
