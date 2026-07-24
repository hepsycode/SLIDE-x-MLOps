"""Models module for SLIDE-x MLOps."""

from .registry import ModelRegistry
from .trainers.base import BaseTrainer
from .trainers.sklearn import SklearnTrainer
from .evaluation import ModelEvaluator
from .promotion import ModelPromoter

__all__ = [
    "ModelRegistry",
    "BaseTrainer",
    "SklearnTrainer",
    "ModelEvaluator",
    "ModelPromoter",
]
