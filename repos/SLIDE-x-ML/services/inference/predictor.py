"""Model Predictor for SLIDE-x-ML inference service."""

import hashlib
import logging
from datetime import datetime
from typing import Any, Optional

import numpy as np
import pandas as pd

from config.settings import HW_TARGETS, SW_TARGETS, ISAType, TargetType, get_settings
from services.inference.cache import PredictionCache
from services.training.registry import ModelRegistry

logger = logging.getLogger(__name__)


class ModelPredictor:
    """Serve predictions from trained SLIDE-x models."""

    def __init__(self, use_cache: bool = True):
        self.settings = get_settings()
        self.registry = ModelRegistry()
        self.cache = PredictionCache() if use_cache else None
        self._loaded_models: dict[str, Any] = {}

    def _get_model_key(self, isa: ISAType, target: TargetType) -> str:
        """Generate model key for caching."""
        return f"{isa.value}_{target.value}"

    def _load_model(
        self,
        isa: ISAType,
        target: TargetType,
        version: Optional[str] = None,
        force_reload: bool = False,
    ) -> Any:
        """Load model with caching.

        Args:
            isa: ISA type
            target: Target type
            version: Specific version (optional)
            force_reload: Force reload even if cached

        Returns:
            Loaded model
        """
        key = self._get_model_key(isa, target)

        if not force_reload and key in self._loaded_models:
            return self._loaded_models[key]

        model = self.registry.load_model(isa, target, version=version)
        self._loaded_models[key] = model

        logger.info(f"Loaded model for {isa.value}/{target.value}")
        return model

    def _compute_input_hash(self, features: pd.DataFrame) -> str:
        """Compute hash of input features for caching."""
        content = features.to_json()
        return hashlib.sha256(content.encode()).hexdigest()[:32]

    def predict(
        self,
        isa: ISAType,
        target: TargetType,
        features: pd.DataFrame,
        version: Optional[str] = None,
        use_cache: bool = True,
    ) -> dict:
        """Generate predictions for given features.

        Args:
            isa: ISA type
            target: Target type
            features: Feature DataFrame
            version: Model version (optional)
            use_cache: Whether to use prediction cache

        Returns:
            Prediction result dict
        """
        # Check cache
        if use_cache and self.cache:
            input_hash = self._compute_input_hash(features)
            cache_key = f"{isa.value}_{target.value}_{input_hash}"
            cached = self.cache.get(cache_key)
            if cached is not None:
                logger.debug("Returning cached prediction")
                return cached

        # Load model and predict
        model = self._load_model(isa, target, version=version)
        predictions = model.predict(features)

        result = {
            "isa": isa.value,
            "target": target.value,
            "predictions": predictions.tolist(),
            "num_samples": len(predictions),
            "timestamp": datetime.utcnow().isoformat(),
            "model_version": version
            or self.registry.get_latest_version(isa, target, stage="Production"),
        }

        # Cache result
        if use_cache and self.cache:
            self.cache.set(cache_key, result)

        return result

    def predict_batch(
        self,
        isa: ISAType,
        targets: list[TargetType],
        features: pd.DataFrame,
        version: Optional[str] = None,
    ) -> dict:
        """Generate predictions for multiple targets.

        Args:
            isa: ISA type
            targets: List of target types
            features: Feature DataFrame
            version: Model version (optional)

        Returns:
            Dict mapping target names to predictions
        """
        results = {}

        for target in targets:
            try:
                result = self.predict(
                    isa=isa,
                    target=target,
                    features=features,
                    version=version,
                )
                results[target.value] = result
            except Exception as e:
                logger.error(f"Failed to predict {target.value}: {e}")
                results[target.value] = {"error": str(e)}

        return {
            "isa": isa.value,
            "num_targets": len(targets),
            "results": results,
            "timestamp": datetime.utcnow().isoformat(),
        }

    def predict_all_targets(
        self,
        isa: ISAType,
        features: pd.DataFrame,
        version: Optional[str] = None,
    ) -> dict:
        """Predict all available targets for an ISA.

        Args:
            isa: ISA type
            features: Feature DataFrame
            version: Model version (optional)

        Returns:
            Dict with all target predictions
        """
        # Determine available targets based on ISA
        if isa == ISAType.ARTIX7:
            targets = HW_TARGETS
        else:
            targets = SW_TARGETS

        return self.predict_batch(
            isa=isa,
            targets=targets,
            features=features,
            version=version,
        )

    def predict_single(
        self,
        isa: ISAType,
        target: TargetType,
        feature_dict: dict,
        version: Optional[str] = None,
    ) -> dict:
        """Predict for a single sample from dict input.

        Args:
            isa: ISA type
            target: Target type
            feature_dict: Dict of feature values
            version: Model version (optional)

        Returns:
            Single prediction result
        """
        features = pd.DataFrame([feature_dict])
        result = self.predict(isa, target, features, version=version, use_cache=False)

        return {
            "isa": isa.value,
            "target": target.value,
            "prediction": result["predictions"][0],
            "model_version": result["model_version"],
            "timestamp": result["timestamp"],
        }

    def get_model_info(
        self,
        isa: ISAType,
        target: TargetType,
    ) -> dict:
        """Get information about loaded model.

        Args:
            isa: ISA type
            target: Target type

        Returns:
            Model information dict
        """
        version = self.registry.get_latest_version(isa, target, stage="Production")
        info = self.registry.get_model_info(isa, target, version) if version else None

        return {
            "isa": isa.value,
            "target": target.value,
            "production_version": version,
            "info": info,
            "is_loaded": self._get_model_key(isa, target) in self._loaded_models,
        }

    def clear_cache(self) -> None:
        """Clear prediction cache and unload models."""
        self._loaded_models.clear()
        if self.cache:
            self.cache.clear()
        logger.info("Cleared model cache")
