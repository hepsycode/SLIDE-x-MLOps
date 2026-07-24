"""Data Quality Checker for SLIDE-x-ML validation service."""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import numpy as np
import pandas as pd

from config.settings import ISAType, get_settings

logger = logging.getLogger(__name__)


@dataclass
class QualityReport:
    """Data quality report structure."""

    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    isa: Optional[str] = None
    version: Optional[str] = None
    row_count: int = 0
    column_count: int = 0
    checks: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    score: float = 100.0

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "isa": self.isa,
            "version": self.version,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "checks": self.checks,
            "warnings": self.warnings,
            "errors": self.errors,
            "score": self.score,
            "passed": self.passed,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


class QualityChecker:
    """Check data quality for SLIDE-x datasets."""

    def __init__(self):
        self.settings = get_settings()

    def check_completeness(
        self,
        df: pd.DataFrame,
        threshold: float = 0.95,
    ) -> dict:
        """Check data completeness (non-null ratio).

        Args:
            df: Input DataFrame
            threshold: Minimum completeness ratio

        Returns:
            Check result dict
        """
        completeness = df.notna().mean()
        overall = completeness.mean()

        failing_cols = completeness[completeness < threshold].to_dict()

        return {
            "name": "completeness",
            "passed": overall >= threshold,
            "value": round(overall, 4),
            "threshold": threshold,
            "failing_columns": failing_cols,
        }

    def check_uniqueness(
        self,
        df: pd.DataFrame,
        columns: Optional[list[str]] = None,
    ) -> dict:
        """Check for duplicate rows.

        Args:
            df: Input DataFrame
            columns: Columns to check for uniqueness

        Returns:
            Check result dict
        """
        if columns is None:
            # Default: check inputName for uniqueness
            columns = ["inputName"] if "inputName" in df.columns else None

        if columns:
            duplicates = df.duplicated(subset=columns, keep=False).sum()
        else:
            duplicates = df.duplicated(keep=False).sum()

        return {
            "name": "uniqueness",
            "passed": duplicates == 0,
            "duplicates": int(duplicates),
            "columns_checked": columns,
        }

    def check_value_ranges(
        self,
        df: pd.DataFrame,
        isa: Optional[ISAType] = None,
    ) -> dict:
        """Check that values are within expected ranges.

        Args:
            df: Input DataFrame
            isa: ISA type for context-specific ranges

        Returns:
            Check result dict
        """
        violations = []

        # Target columns should be positive
        target_cols = ["clockCycles", "assemblyInstr", "MOPS", "MIPS", "MFLOPS"]
        for col in target_cols:
            if col in df.columns:
                negatives = (df[col] < 0).sum()
                if negatives > 0:
                    violations.append({
                        "column": col,
                        "issue": "negative_values",
                        "count": int(negatives),
                    })

        # Halstead metrics should be non-negative
        halstead_cols = ["Total_Operators", "Total_Operands", "Volume", "Effort"]
        for col in halstead_cols:
            if col in df.columns:
                negatives = (df[col] < 0).sum()
                if negatives > 0:
                    violations.append({
                        "column": col,
                        "issue": "negative_values",
                        "count": int(negatives),
                    })

        # Cyclomatic complexity should be >= 1
        if "Cyclomatic_Complexity" in df.columns:
            invalid = (df["Cyclomatic_Complexity"] < 1).sum()
            if invalid > 0:
                violations.append({
                    "column": "Cyclomatic_Complexity",
                    "issue": "below_minimum",
                    "count": int(invalid),
                    "minimum": 1,
                })

        return {
            "name": "value_ranges",
            "passed": len(violations) == 0,
            "violations": violations,
        }

    def check_schema(
        self,
        df: pd.DataFrame,
        isa: Optional[ISAType] = None,
    ) -> dict:
        """Check schema compliance.

        Args:
            df: Input DataFrame
            isa: ISA type for schema requirements

        Returns:
            Check result dict
        """
        contract = self.settings.data_contract
        missing_required = []
        type_mismatches = []

        # Check required metadata columns
        for col in contract.metadata_columns:
            if col not in df.columns:
                missing_required.append(col)

        # Check numeric column types
        numeric_cols = (
            contract.halstead_columns
            + contract.structure_columns
            + contract.sw_target_columns
        )

        for col in numeric_cols:
            if col in df.columns:
                if not pd.api.types.is_numeric_dtype(df[col]):
                    type_mismatches.append({
                        "column": col,
                        "expected": "numeric",
                        "actual": str(df[col].dtype),
                    })

        # FPGA-specific columns
        if isa == ISAType.ARTIX7:
            for col in contract.fpga_columns:
                if col not in df.columns:
                    missing_required.append(col)

        return {
            "name": "schema",
            "passed": len(missing_required) == 0 and len(type_mismatches) == 0,
            "missing_columns": missing_required,
            "type_mismatches": type_mismatches,
        }

    def check_statistical_properties(
        self,
        df: pd.DataFrame,
    ) -> dict:
        """Check statistical properties of the data.

        Args:
            df: Input DataFrame

        Returns:
            Check result dict with statistics
        """
        numeric_df = df.select_dtypes(include=[np.number])

        # Calculate statistics
        stats = {
            "mean": numeric_df.mean().to_dict(),
            "std": numeric_df.std().to_dict(),
            "min": numeric_df.min().to_dict(),
            "max": numeric_df.max().to_dict(),
            "median": numeric_df.median().to_dict(),
        }

        # Check for potential issues
        issues = []

        # Check for zero variance columns
        zero_var_cols = numeric_df.columns[numeric_df.std() == 0].tolist()
        if zero_var_cols:
            issues.append({
                "issue": "zero_variance",
                "columns": zero_var_cols,
            })

        # Check for highly skewed columns
        for col in numeric_df.columns:
            skewness = numeric_df[col].skew()
            if abs(skewness) > 10:
                issues.append({
                    "issue": "high_skewness",
                    "column": col,
                    "skewness": round(skewness, 2),
                })

        return {
            "name": "statistical_properties",
            "passed": len(issues) == 0,
            "statistics": stats,
            "issues": issues,
        }

    def run_all_checks(
        self,
        df: pd.DataFrame,
        isa: Optional[ISAType] = None,
        version: Optional[str] = None,
    ) -> QualityReport:
        """Run all quality checks and generate report.

        Args:
            df: Input DataFrame
            isa: ISA type
            version: Dataset version

        Returns:
            QualityReport with all results
        """
        report = QualityReport(
            isa=isa.value if isa else None,
            version=version,
            row_count=len(df),
            column_count=len(df.columns),
        )

        # Run all checks
        checks = [
            self.check_completeness(df),
            self.check_uniqueness(df),
            self.check_value_ranges(df, isa),
            self.check_schema(df, isa),
            self.check_statistical_properties(df),
        ]

        report.checks = checks

        # Calculate score
        passed_checks = sum(1 for c in checks if c["passed"])
        report.score = round(100 * passed_checks / len(checks), 1)

        # Collect errors and warnings
        for check in checks:
            if not check["passed"]:
                if check["name"] in ["schema", "value_ranges"]:
                    report.errors.append(f"Check '{check['name']}' failed")
                else:
                    report.warnings.append(f"Check '{check['name']}' has issues")

        logger.info(
            f"Quality check complete: score={report.score}, "
            f"errors={len(report.errors)}, warnings={len(report.warnings)}"
        )

        return report
