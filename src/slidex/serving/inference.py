"""Inference service for SLIDE-x models."""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from slidex.config import get_settings, ISA
from slidex.models import ModelRegistry
from slidex.features import FeatureCache

logger = logging.getLogger(__name__)


class InferenceService:
    """Service for model inference with caching."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self.registry = ModelRegistry(self.settings)
        self.cache = FeatureCache(self.settings)
        self._models: dict[ISA, Any] = {}

    def load_model(self, isa: ISA, version: Optional[int] = None) -> Any:
        """Load and cache model for an ISA."""
        if isa in self._models and version is None:
            return self._models[isa]

        model = self.registry.load_model(isa, version=version)
        if version is None:
            self._models[isa] = model

        return model

    def predict(
        self,
        isa: ISA,
        features: dict[str, float],
        model_version: Optional[int] = None,
    ) -> dict[str, float]:
        """Make a single prediction.

        Args:
            isa: ISA type
            features: Feature dictionary
            model_version: Optional specific model version

        Returns:
            Prediction dictionary
        """
        model = self.load_model(isa, version=model_version)

        # Convert to DataFrame
        features_df = pd.DataFrame([features])

        # Predict
        predictions = model.predict(features_df)

        if predictions.ndim == 1:
            predictions = predictions.reshape(1, -1)

        # Format result
        result = {
            "clock_cycles": float(predictions[0, 0]),
        }

        return result

    def predict_batch(
        self,
        isa: ISA,
        samples: list[dict[str, float]],
        model_version: Optional[int] = None,
    ) -> list[dict[str, float]]:
        """Make batch predictions.

        Args:
            isa: ISA type
            samples: List of feature dictionaries
            model_version: Optional specific model version

        Returns:
            List of prediction dictionaries
        """
        model = self.load_model(isa, version=model_version)

        # Convert to DataFrame
        features_df = pd.DataFrame(samples)

        # Predict
        predictions = model.predict(features_df)

        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)

        # Format results
        results = []
        for i in range(len(predictions)):
            results.append({"clock_cycles": float(predictions[i, 0])})

        return results

    def reload_model(self, isa: ISA) -> None:
        """Force reload model for an ISA."""
        if isa in self._models:
            del self._models[isa]

        self._models[isa] = self.registry.load_model(isa)
        self.cache.invalidate_isa(isa)

        logger.info(f"Reloaded model for {isa.value}")

    def get_loaded_models(self) -> list[str]:
        """Get list of currently loaded models."""
        return [isa.value for isa in self._models.keys()]
