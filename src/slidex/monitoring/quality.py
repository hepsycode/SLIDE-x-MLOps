"""Data quality checking module for SLIDE-x."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from evidently.metric_preset import DataQualityPreset
from evidently.report import Report

from slidex.config import get_settings, ISA
from slidex.data.loaders import PostgresLoader

logger = logging.getLogger(__name__)


@dataclass
class QualityCheckResult:
    """Result of a data quality check."""
    check_type: str
    passed: bool
    details: dict = field(default_factory=dict)


@dataclass
class QualityReport:
    """Complete data quality report."""
    isa: ISA
    version: str
    total_rows: int
    total_columns: int
    checks: list[QualityCheckResult]
    overall_passed: bool
    evidently_report_path: Optional[str] = None


class DataQualityChecker:
    """Handles data quality validation for SLIDE-x datasets."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self.postgres = PostgresLoader(self.settings)

    def check_missing_values(
        self,
        df: pd.DataFrame,
        threshold: float = 0.1,
    ) -> QualityCheckResult:
        """Check for missing values.

        Args:
            df: Input DataFrame
            threshold: Maximum allowed missing rate per column

        Returns:
            QualityCheckResult
        """
        missing_rates = df.isnull().mean()
        columns_over_threshold = missing_rates[missing_rates > threshold]

        passed = len(columns_over_threshold) == 0

        return QualityCheckResult(
            check_type="missing_values",
            passed=passed,
            details={
                "total_missing_rate": df.isnull().mean().mean(),
                "columns_over_threshold": columns_over_threshold.to_dict(),
                "threshold": threshold,
            },
        )

    def check_duplicates(
        self,
        df: pd.DataFrame,
        threshold: float = 0.05,
    ) -> QualityCheckResult:
        """Check for duplicate rows.

        Args:
            df: Input DataFrame
            threshold: Maximum allowed duplicate rate

        Returns:
            QualityCheckResult
        """
        duplicate_rate = df.duplicated().mean()
        passed = duplicate_rate <= threshold

        return QualityCheckResult(
            check_type="duplicates",
            passed=passed,
            details={
                "duplicate_rate": duplicate_rate,
                "duplicate_count": df.duplicated().sum(),
                "threshold": threshold,
            },
        )

    def check_outliers(
        self,
        df: pd.DataFrame,
        method: str = "iqr",
        threshold: float = 0.1,
        iqr_multiplier: float = 3.0,
    ) -> QualityCheckResult:
        """Check for outliers in numeric columns.

        Args:
            df: Input DataFrame
            method: 'iqr' or 'zscore'
            threshold: Maximum allowed outlier rate per column
            iqr_multiplier: IQR multiplier for outlier detection

        Returns:
            QualityCheckResult
        """
        numeric_df = df.select_dtypes(include=[np.number])
        outlier_rates = {}

        for col in numeric_df.columns:
            if method == "iqr":
                Q1 = numeric_df[col].quantile(0.25)
                Q3 = numeric_df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - iqr_multiplier * IQR
                upper = Q3 + iqr_multiplier * IQR
                outliers = ((numeric_df[col] < lower) | (numeric_df[col] > upper)).mean()
            else:  # zscore
                mean = numeric_df[col].mean()
                std = numeric_df[col].std()
                if std > 0:
                    z_scores = np.abs((numeric_df[col] - mean) / std)
                    outliers = (z_scores > 3).mean()
                else:
                    outliers = 0.0

            outlier_rates[col] = outliers

        columns_over_threshold = {
            col: rate for col, rate in outlier_rates.items() if rate > threshold
        }
        passed = len(columns_over_threshold) == 0

        return QualityCheckResult(
            check_type="outliers",
            passed=passed,
            details={
                "method": method,
                "threshold": threshold,
                "columns_over_threshold": columns_over_threshold,
                "avg_outlier_rate": np.mean(list(outlier_rates.values())),
            },
        )

    def check_data_types(
        self,
        df: pd.DataFrame,
        expected_numeric_ratio: float = 0.5,
    ) -> QualityCheckResult:
        """Check data types are as expected.

        Args:
            df: Input DataFrame
            expected_numeric_ratio: Minimum ratio of numeric columns

        Returns:
            QualityCheckResult
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        numeric_ratio = len(numeric_cols) / len(df.columns) if len(df.columns) > 0 else 0

        passed = numeric_ratio >= expected_numeric_ratio

        return QualityCheckResult(
            check_type="data_types",
            passed=passed,
            details={
                "numeric_columns": len(numeric_cols),
                "total_columns": len(df.columns),
                "numeric_ratio": numeric_ratio,
                "expected_ratio": expected_numeric_ratio,
                "dtypes": df.dtypes.astype(str).to_dict(),
            },
        )

    def check_value_ranges(
        self,
        df: pd.DataFrame,
        expected_positive: list[str] = None,
    ) -> QualityCheckResult:
        """Check that values are in expected ranges.

        Args:
            df: Input DataFrame
            expected_positive: Columns that should be positive

        Returns:
            QualityCheckResult
        """
        expected_positive = expected_positive or []
        violations = {}

        for col in expected_positive:
            if col in df.columns:
                negative_count = (df[col] < 0).sum()
                if negative_count > 0:
                    violations[col] = {
                        "negative_count": int(negative_count),
                        "negative_rate": float((df[col] < 0).mean()),
                    }

        passed = len(violations) == 0

        return QualityCheckResult(
            check_type="value_ranges",
            passed=passed,
            details={
                "violations": violations,
                "checked_columns": expected_positive,
            },
        )

    def check_row_count(
        self,
        df: pd.DataFrame,
        min_rows: int = 100,
    ) -> QualityCheckResult:
        """Check minimum row count.

        Args:
            df: Input DataFrame
            min_rows: Minimum required rows

        Returns:
            QualityCheckResult
        """
        passed = len(df) >= min_rows

        return QualityCheckResult(
            check_type="row_count",
            passed=passed,
            details={
                "actual_rows": len(df),
                "min_required": min_rows,
            },
        )

    def run_full_check(
        self,
        df: pd.DataFrame,
        isa: ISA,
        version: str,
        save_to_db: bool = True,
    ) -> QualityReport:
        """Run all quality checks.

        Args:
            df: Input DataFrame
            isa: ISA type
            version: Data version
            save_to_db: Whether to save results to PostgreSQL

        Returns:
            QualityReport with all check results
        """
        checks = [
            self.check_missing_values(df),
            self.check_duplicates(df),
            self.check_outliers(df),
            self.check_data_types(df),
            self.check_row_count(df),
        ]

        # Add SLIDE-x specific checks
        positive_columns = [
            "clock_cycles", "execution_time", "power", "area",
            "num_instructions", "num_basic_blocks",
        ]
        checks.append(self.check_value_ranges(df, expected_positive=positive_columns))

        overall_passed = all(c.passed for c in checks)

        # Save to PostgreSQL
        if save_to_db:
            for check in checks:
                try:
                    with self.postgres.cursor(commit=True) as cur:
                        cur.execute(
                            """
                            INSERT INTO monitoring.quality_checks
                                (isa, version, check_type, passed, details)
                            VALUES (%s, %s, %s, %s, %s)
                            """,
                            (isa.value, version, check.check_type, check.passed, check.details),
                        )
                except Exception as e:
                    logger.warning(f"Could not save quality check: {e}")

        report = QualityReport(
            isa=isa,
            version=version,
            total_rows=len(df),
            total_columns=len(df.columns),
            checks=checks,
            overall_passed=overall_passed,
        )

        logger.info(
            f"Quality check for {isa.value} v{version}: "
            f"passed={overall_passed}, checks={len(checks)}"
        )

        return report

    def run_evidently_report(
        self,
        df: pd.DataFrame,
        output_path: Optional[str] = None,
    ) -> dict:
        """Generate Evidently data quality report.

        Args:
            df: Input DataFrame
            output_path: Optional path to save HTML report

        Returns:
            Report as dictionary
        """
        report = Report(metrics=[DataQualityPreset()])
        report.run(reference_data=df, current_data=df)

        if output_path:
            report.save_html(output_path)
            logger.info(f"Saved Evidently report to {output_path}")

        return report.as_dict()
