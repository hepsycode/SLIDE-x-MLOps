"""Evaluation Service for SLIDE-x-ML."""

from services.evaluation.evaluator import ModelEvaluator
from services.evaluation.reporter import ReportGenerator

__all__ = ["ModelEvaluator", "ReportGenerator"]
