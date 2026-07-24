"""Training Service for SLIDE-x-ML."""

from services.training.trainer import AutoMLTrainer
from services.training.registry import ModelRegistry

__all__ = ["AutoMLTrainer", "ModelRegistry"]
