"""Report Generator for SLIDE-x-ML evaluation service."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from config.settings import ISAType, TargetType, get_settings
from services.evaluation.evaluator import EvaluationResult

logger = logging.getLogger(__name__)


class ReportGenerator:
    """Generate evaluation reports for SLIDE-x models."""

    def __init__(self):
        self.settings = get_settings()

    def generate_summary_report(
        self,
        results: list[EvaluationResult],
    ) -> pd.DataFrame:
        """Generate summary DataFrame from multiple evaluations.

        Args:
            results: List of evaluation results

        Returns:
            Summary DataFrame
        """
        records = []
        for r in results:
            record = {
                "model": r.model_name,
                "version": r.model_version,
                "isa": r.isa,
                "target": r.target,
                "timestamp": r.timestamp,
                **r.metrics,
                **r.percentile_errors,
            }
            records.append(record)

        return pd.DataFrame(records)

    def generate_comparison_report(
        self,
        results_by_isa: dict[str, list[EvaluationResult]],
    ) -> dict:
        """Generate cross-ISA comparison report.

        Args:
            results_by_isa: Dict of ISA to evaluation results

        Returns:
            Comparison report dict
        """
        report = {
            "generated_at": datetime.utcnow().isoformat(),
            "isa_summaries": {},
            "cross_isa_comparison": {},
        }

        # Per-ISA summaries
        for isa, results in results_by_isa.items():
            df = self.generate_summary_report(results)
            report["isa_summaries"][isa] = {
                "num_models": len(results),
                "best_mae": float(df["mae"].min()),
                "best_r2": float(df["r2"].max()),
                "avg_mae": float(df["mae"].mean()),
                "avg_r2": float(df["r2"].mean()),
            }

        # Cross-ISA comparison
        all_results = []
        for results in results_by_isa.values():
            all_results.extend(results)

        if all_results:
            df = self.generate_summary_report(all_results)
            report["cross_isa_comparison"] = {
                "total_models": len(all_results),
                "overall_avg_mae": float(df["mae"].mean()),
                "overall_avg_r2": float(df["r2"].mean()),
                "best_isa_by_mae": df.loc[df["mae"].idxmin(), "isa"],
                "best_isa_by_r2": df.loc[df["r2"].idxmax(), "isa"],
            }

        return report

    def generate_html_report(
        self,
        result: EvaluationResult,
        output_path: Optional[Path] = None,
    ) -> str:
        """Generate HTML evaluation report.

        Args:
            result: Evaluation result
            output_path: Optional path to save HTML

        Returns:
            HTML string
        """
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>SLIDE-x Evaluation Report - {result.model_name}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; }}
        h1 {{ color: #333; }}
        h2 {{ color: #666; border-bottom: 2px solid #eee; padding-bottom: 10px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
        th {{ background-color: #4CAF50; color: white; }}
        tr:nth-child(even) {{ background-color: #f2f2f2; }}
        .metric-good {{ color: green; }}
        .metric-bad {{ color: red; }}
        .summary-box {{ background: #f9f9f9; padding: 20px; border-radius: 8px; margin: 20px 0; }}
    </style>
</head>
<body>
    <h1>SLIDE-x Model Evaluation Report</h1>

    <div class="summary-box">
        <h2>Model Information</h2>
        <table>
            <tr><th>Property</th><th>Value</th></tr>
            <tr><td>Model Name</td><td>{result.model_name}</td></tr>
            <tr><td>Version</td><td>{result.model_version}</td></tr>
            <tr><td>ISA</td><td>{result.isa}</td></tr>
            <tr><td>Target</td><td>{result.target}</td></tr>
            <tr><td>Timestamp</td><td>{result.timestamp}</td></tr>
        </table>
    </div>

    <h2>Performance Metrics</h2>
    <table>
        <tr><th>Metric</th><th>Value</th></tr>
"""

        for metric, value in result.metrics.items():
            formatted = f"{value:.4f}" if isinstance(value, float) else str(value)
            html += f"        <tr><td>{metric}</td><td>{formatted}</td></tr>\n"

        html += """    </table>

    <h2>Error Percentiles</h2>
    <table>
        <tr><th>Percentile</th><th>Error</th></tr>
"""

        for percentile, error in result.percentile_errors.items():
            html += f"        <tr><td>{percentile}</td><td>{error:.4f}</td></tr>\n"

        html += """    </table>

    <footer style="margin-top: 40px; color: #999; font-size: 12px;">
        Generated by SLIDE-x-ML MLOps Pipeline
    </footer>
</body>
</html>
"""

        if output_path:
            output_path = Path(output_path)
            output_path.write_text(html)
            logger.info(f"HTML report saved to {output_path}")

        return html

    def generate_json_report(
        self,
        result: EvaluationResult,
        output_path: Optional[Path] = None,
    ) -> str:
        """Generate JSON evaluation report.

        Args:
            result: Evaluation result
            output_path: Optional path to save JSON

        Returns:
            JSON string
        """
        report = {
            "report_type": "evaluation",
            "generated_at": datetime.utcnow().isoformat(),
            **result.to_dict(),
        }

        json_str = json.dumps(report, indent=2)

        if output_path:
            output_path = Path(output_path)
            output_path.write_text(json_str)
            logger.info(f"JSON report saved to {output_path}")

        return json_str

    def generate_benchmark_report(
        self,
        training_results: pd.DataFrame,
        evaluation_results: list[EvaluationResult],
        isa: ISAType,
    ) -> dict:
        """Generate benchmark report for research documentation.

        Args:
            training_results: DataFrame with training comparisons
            evaluation_results: List of evaluation results
            isa: ISA type

        Returns:
            Benchmark report dict
        """
        eval_df = self.generate_summary_report(evaluation_results)

        report = {
            "title": f"SLIDE-x-ML Benchmark Report - {isa.value}",
            "generated_at": datetime.utcnow().isoformat(),
            "isa": isa.value,
            "configuration": {
                "test_size": self.settings.training.test_size,
                "val_size": self.settings.training.val_size,
                "cv_folds": self.settings.training.cv_folds,
                "random_state": self.settings.training.random_state,
            },
            "training_summary": {
                "num_models_trained": len(training_results),
                "best_model": training_results.iloc[0]["model"]
                if len(training_results) > 0
                else None,
                "best_cv_mae": float(training_results.iloc[0]["cv_mae_mean"])
                if len(training_results) > 0
                else None,
            },
            "evaluation_summary": {
                "num_evaluations": len(evaluation_results),
                "test_mae": float(eval_df["mae"].mean()) if len(eval_df) > 0 else None,
                "test_r2": float(eval_df["r2"].mean()) if len(eval_df) > 0 else None,
            },
            "model_rankings": training_results[["model", "mae", "r2", "cv_mae_mean"]]
            .to_dict("records")
            if len(training_results) > 0
            else [],
        }

        return report
