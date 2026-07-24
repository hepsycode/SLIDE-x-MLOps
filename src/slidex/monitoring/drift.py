"""Data drift detection module for SLIDE-x."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from slidex.config import get_settings, ISA
from slidex.data.loaders import MinioLoader, PostgresLoader

logger = logging.getLogger(__name__)


@dataclass
class DriftResult:
    """Result of drift detection."""
    isa: ISA
    reference_version: str
    current_version: str
    drift_share: float
    drifted_columns: int
    total_columns: int
    drift_detected: bool
    should_retrain: bool
    report_path: Optional[str]
    drifted_features: list[str]


class DriftDetector:
    """Handles data drift detection using Evidently."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self.minio = MinioLoader(self.settings)
        self.postgres = PostgresLoader(self.settings)

    def detect_drift(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        isa: ISA,
        reference_version: str,
        current_version: str,
        threshold: float = 0.3,
        save_report: bool = True,
    ) -> DriftResult:
        """Detect data drift between reference and current data.

        Args:
            reference_df: Reference (training) data
            current_df: Current (production) data
            isa: ISA type
            reference_version: Version tag for reference data
            current_version: Version tag for current data
            threshold: Drift threshold (share of drifted columns)
            save_report: Whether to save HTML report

        Returns:
            DriftResult with drift metrics
        """
        # Select only numeric columns
        numeric_cols = reference_df.select_dtypes(include=['number']).columns.tolist()
        current_numeric = current_df.select_dtypes(include=['number']).columns.tolist()

        # Use intersection of columns
        common_cols = list(set(numeric_cols) & set(current_numeric))

        if not common_cols:
            logger.warning("No common numeric columns for drift detection")
            return DriftResult(
                isa=isa,
                reference_version=reference_version,
                current_version=current_version,
                drift_share=0.0,
                drifted_columns=0,
                total_columns=0,
                drift_detected=False,
                should_retrain=False,
                report_path=None,
                drifted_features=[],
            )

        ref_subset = reference_df[common_cols].copy()
        cur_subset = current_df[common_cols].copy()

        # Run Evidently drift detection
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref_subset, current_data=cur_subset)

        # Extract drift metrics from report
        report_dict = report.as_dict()
        drift_share, drifted_cols, total_cols, drifted_features = self._extract_drift_metrics(report_dict)

        drift_detected = drift_share >= threshold

        # Check if production model exists
        has_production_model = self._check_production_model(isa)

        # Should retrain if drift detected OR no production model
        should_retrain = drift_detected or not has_production_model

        # Save report
        report_path = None
        if save_report:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_filename = f"drift_report_{isa.value}_{timestamp}.html"

            # Save locally first
            local_path = Path(self.settings.reports_dir) / report_filename
            local_path.parent.mkdir(parents=True, exist_ok=True)
            report.save_html(str(local_path))

            # Upload to MinIO
            try:
                report_path = self.minio.upload_file(
                    local_path=local_path,
                    bucket=self.settings.minio.bucket_reports,
                    remote_path=f"drift/{isa.value}/{report_filename}",
                )
            except Exception as e:
                logger.warning(f"Could not upload report to MinIO: {e}")
                report_path = str(local_path)

        # Register in PostgreSQL
        try:
            self.postgres.register_drift_run(
                isa=isa,
                reference_version=reference_version,
                current_version=current_version,
                drift_share=drift_share,
                drifted_columns=drifted_cols,
                total_columns=total_cols,
                drift_detected=drift_detected,
                should_retrain=should_retrain,
                report_path=report_path,
                metadata={
                    "threshold": threshold,
                    "drifted_features": drifted_features,
                },
            )
        except Exception as e:
            logger.warning(f"Could not register drift run: {e}")

        result = DriftResult(
            isa=isa,
            reference_version=reference_version,
            current_version=current_version,
            drift_share=drift_share,
            drifted_columns=drifted_cols,
            total_columns=total_cols,
            drift_detected=drift_detected,
            should_retrain=should_retrain,
            report_path=report_path,
            drifted_features=drifted_features,
        )

        logger.info(
            f"Drift detection for {isa.value}: "
            f"share={drift_share:.2%}, detected={drift_detected}, retrain={should_retrain}"
        )

        return result

    def _extract_drift_metrics(
        self,
        report_dict: dict,
    ) -> tuple[float, int, int, list[str]]:
        """Extract drift metrics from Evidently report."""
        drift_share = 0.0
        drifted_cols = 0
        total_cols = 0
        drifted_features = []

        metrics = report_dict.get("metrics", [])
        for m in metrics:
            result = m.get("result") or {}

            # Dataset-level metrics
            if "share_of_drifted_columns" in result:
                drift_share = float(result.get("share_of_drifted_columns") or 0.0)
            if "number_of_drifted_columns" in result:
                drifted_cols = int(result.get("number_of_drifted_columns") or 0)
            if "number_of_columns" in result:
                total_cols = int(result.get("number_of_columns") or 0)

            # Per-column drift info
            drift_by_columns = result.get("drift_by_columns", {})
            for col_name, col_data in drift_by_columns.items():
                if isinstance(col_data, dict) and col_data.get("drift_detected", False):
                    drifted_features.append(col_name)

        return drift_share, drifted_cols, total_cols, drifted_features

    def _check_production_model(self, isa: ISA) -> bool:
        """Check if a production model exists for the ISA."""
        try:
            import mlflow
            from mlflow.tracking import MlflowClient

            mlflow.set_tracking_uri(self.settings.mlflow.tracking_uri)
            client = MlflowClient()
            model_name = self.settings.mlflow.get_model_name(isa.value)
            prod_versions = client.get_latest_versions(model_name, stages=["Production"])
            return bool(prod_versions)
        except Exception:
            return False

    def detect_drift_from_splits(
        self,
        isa: ISA,
        reference_version: str,
        current_version: str,
        threshold: float = 0.3,
    ) -> DriftResult:
        """Detect drift using stored splits.

        Args:
            isa: ISA type
            reference_version: Reference data version
            current_version: Current data version
            threshold: Drift threshold

        Returns:
            DriftResult
        """
        # Load reference data
        ref_path = f"{isa.value}/{reference_version}/train.parquet"
        reference_df = self.minio.download_dataframe(
            bucket=self.settings.minio.bucket_cleaned,
            path=ref_path,
            format="parquet",
        )

        # Load current data
        cur_path = f"{isa.value}/{current_version}/train.parquet"
        current_df = self.minio.download_dataframe(
            bucket=self.settings.minio.bucket_cleaned,
            path=cur_path,
            format="parquet",
        )

        return self.detect_drift(
            reference_df=reference_df,
            current_df=current_df,
            isa=isa,
            reference_version=reference_version,
            current_version=current_version,
            threshold=threshold,
        )

    def get_drift_history(
        self,
        isa: ISA,
        limit: int = 10,
    ) -> list[dict]:
        """Get drift detection history for an ISA.

        Returns:
            List of drift run records
        """
        with self.postgres.cursor() as cur:
            cur.execute(
                """
                SELECT * FROM monitoring.drift_runs
                WHERE isa = %s
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (isa.value, limit),
            )
            return cur.fetchall()

    def write_summary_json(
        self,
        result: DriftResult,
        output_path: Path,
    ) -> None:
        """Write drift summary for Airflow consumption.

        Args:
            result: DriftResult
            output_path: Path for JSON output
        """
        summary = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "isa": result.isa.value,
            "reference_version": result.reference_version,
            "current_version": result.current_version,
            "drift_share": result.drift_share,
            "drifted_columns": result.drifted_columns,
            "total_columns": result.total_columns,
            "drift_detected": result.drift_detected,
            "should_retrain": result.should_retrain,
            "drifted_features": result.drifted_features,
            "report_path": result.report_path,
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        logger.info(f"Written drift summary to {output_path}")
