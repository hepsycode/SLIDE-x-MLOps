"""Model trainers for SLIDE-x."""

from .base import BaseTrainer
from .sklearn import SklearnTrainer

__all__ = ["BaseTrainer", "SklearnTrainer"]
