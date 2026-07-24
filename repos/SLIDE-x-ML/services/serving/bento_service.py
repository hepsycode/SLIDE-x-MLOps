"""BentoML Service Integration for SLIDE-x-ML.

Handles model packaging, versioning, and distribution via BentoML.
"""

import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import bentoml
import pandas as pd
from bentoml.io import JSON, NumpyNdarray

from config.settings import ISAType, TargetType, get_settings

logger = logging.getLogger(__name__)


class BentoMLModelManager:
    """Manage SLIDE-x models with BentoML for packaging and distribution."""

    def __init__(self):
        self.settings = get_settings()

    def _get_top_features(
        self, feature_importance: dict[str, float], n: int = 10
    ) -> list[tuple[str, float]]:
        """Get top N most important features.

        Args:
            feature_importance: Dictionary of feature importance scores
            n: Number of top features to return

        Returns:
            List of (feature_name, importance) tuples sorted by importance
        """
        if not feature_importance:
            return []

        sorted_features = sorted(
            feature_importance.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )

        return sorted_features[:n]

    def save_model(
        self,
        model: Any,
        isa: ISAType,
        target: TargetType,
        metrics: dict,
        feature_names: Optional[list[str]] = None,
        feature_importance: Optional[dict[str, float]] = None,
        hyperparameters: Optional[dict[str, Any]] = None,
        metadata: Optional[dict] = None,
    ) -> str:
        """Save trained model to BentoML store with rich metadata.

        Args:
            model: Trained sklearn model
            isa: ISA type
            target: Target type
            metrics: Model performance metrics (mae, r2, nrmse, rel, etc.)
            feature_names: List of feature names used for training
            feature_importance: Dictionary of feature importance scores
            hyperparameters: Model hyperparameters
            metadata: Additional metadata (model_type, training_time, etc.)

        Returns:
            BentoML model tag (name:version)
        """
        model_name = f"slidex-{isa.value}-{target.value}"

        # Prepare rich metadata
        model_metadata = {
            # Basic info
            "isa": isa.value,
            "target": target.value,
            "framework": "scikit-learn",
            "created_at": datetime.now().isoformat(),

            # Performance metrics (all available)
            "mae": metrics.get("mae"),
            "rmse": metrics.get("rmse"),
            "r2": metrics.get("r2"),
            "r2_pvalue": metrics.get("r2_pvalue"),
            "mape": metrics.get("mape"),
            "nrmse": metrics.get("nrmse"),
            "nrmspe": metrics.get("nrmspe"),
            "rel": metrics.get("rel"),
            "mse": metrics.get("mse"),
            "explained_variance": metrics.get("explained_variance"),
            "correlation": metrics.get("correlation"),
            "correlation_pvalue": metrics.get("correlation_pvalue"),

            # Feature information
            "num_features": len(feature_names) if feature_names else None,
            "feature_names": feature_names,
            "feature_importance": feature_importance,

            # Top 10 most important features (for quick reference)
            "top_features": self._get_top_features(feature_importance, n=10) if feature_importance else None,

            # Hyperparameters
            "hyperparameters": hyperparameters,
        }

        # Add custom metadata
        if metadata:
            model_metadata.update(metadata)

        # Filter out None values recursively (BentoML doesn't accept None in metadata)
        def remove_none_values(obj):
            """Recursively remove None values from nested structures."""
            if isinstance(obj, dict):
                return {k: remove_none_values(v) for k, v in obj.items() if v is not None}
            elif isinstance(obj, list):
                return [remove_none_values(item) for item in obj if item is not None]
            elif isinstance(obj, tuple):
                filtered = tuple(remove_none_values(item) for item in obj if item is not None)
                return filtered if filtered else None
            else:
                return obj

        model_metadata = remove_none_values(model_metadata)

        # Save to BentoML
        try:
            bento_model = bentoml.sklearn.save_model(
                name=model_name,
                model=model,
                metadata=model_metadata,
                labels={
                    "isa": isa.value,
                    "target": target.value,
                    "framework": "slidex-ml",
                    "mae": str(metrics.get("mae", 0)),  # For filtering/sorting
                    "r2": str(metrics.get("r2", 0)),
                    "rel": str(metrics.get("rel", 0)),
                },
            )

            tag = bento_model.tag
            logger.info(f"Saved model to BentoML: {tag}")
            logger.info(f"  Features: {len(feature_names) if feature_names else 'N/A'}")
            logger.info(f"  MAE: {metrics.get('mae', 'N/A'):.4f}")
            logger.info(f"  R²: {metrics.get('r2', 'N/A'):.4f}")
            logger.info(f"  REL: {metrics.get('rel', 'N/A'):.4f}")

            return str(tag)

        except Exception as e:
            logger.error(f"Failed to save model to BentoML: {e}")
            raise

    def load_model(
        self,
        isa: ISAType,
        target: TargetType,
        version: Optional[str] = None,
    ) -> Any:
        """Load model from BentoML store.

        Args:
            isa: ISA type
            target: Target type
            version: Specific version (optional, defaults to latest)

        Returns:
            Loaded sklearn model
        """
        model_name = f"slidex-{isa.value}-{target.value}"

        tag = f"{model_name}:{version}" if version else f"{model_name}:latest"

        try:
            bento_model = bentoml.sklearn.get(tag)
            logger.info(f"Loaded model from BentoML: {bento_model.tag}")
            return bento_model

        except bentoml.exceptions.NotFound:
            logger.error(f"Model not found in BentoML: {tag}")
            raise

    def get_model_info(
        self,
        isa: ISAType,
        target: TargetType,
        version: Optional[str] = None,
    ) -> dict:
        """Get model metadata from BentoML.

        Args:
            isa: ISA type
            target: Target type
            version: Specific version (optional)

        Returns:
            Model metadata dictionary
        """
        model_name = f"slidex-{isa.value}-{target.value}"
        tag = f"{model_name}:{version}" if version else f"{model_name}:latest"

        try:
            bento_model = bentoml.models.get(tag)

            return {
                "tag": str(bento_model.tag),
                "name": bento_model.tag.name,
                "version": bento_model.tag.version,
                "metadata": bento_model.info.metadata,
                "labels": bento_model.info.labels,
                "creation_time": bento_model.info.creation_time.isoformat(),
            }

        except bentoml.exceptions.NotFound:
            logger.error(f"Model not found: {tag}")
            return {}

    def list_models(
        self,
        isa: Optional[ISAType] = None,
        target: Optional[TargetType] = None,
    ) -> list[dict]:
        """List all models in BentoML store.

        Args:
            isa: Filter by ISA (optional)
            target: Filter by target (optional)

        Returns:
            List of model metadata dictionaries
        """
        models = []

        # Get all models from BentoML
        all_models = bentoml.models.list()

        for bento_model in all_models:
            # Filter by name pattern
            if not bento_model.tag.name.startswith("slidex-"):
                continue

            # Parse ISA and target from name
            parts = bento_model.tag.name.split("-")
            if len(parts) < 3:
                continue

            model_isa = parts[1]
            model_target = "-".join(parts[2:])

            # Apply filters
            if isa and model_isa != isa.value:
                continue

            if target and model_target != target.value:
                continue

            models.append({
                "tag": str(bento_model.tag),
                "name": bento_model.tag.name,
                "version": bento_model.tag.version,
                "isa": model_isa,
                "target": model_target,
                "metadata": bento_model.info.metadata,
                "creation_time": bento_model.info.creation_time.isoformat(),
            })

        return sorted(models, key=lambda m: m["creation_time"], reverse=True)

    def export_model(
        self,
        isa: ISAType,
        target: TargetType,
        output_dir: Path,
        version: Optional[str] = None,
        format: str = "bentoml",
    ) -> Path:
        """Export model for distribution.

        Args:
            isa: ISA type
            target: Target type
            output_dir: Output directory for export
            version: Specific version (optional)
            format: Export format ('bentoml', 'sklearn', 'onnx')

        Returns:
            Path to exported model
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        model_name = f"slidex-{isa.value}-{target.value}"
        tag = f"{model_name}:{version}" if version else f"{model_name}:latest"

        logger.info(f"Exporting model {tag} in format: {format}")

        try:
            bento_model = bentoml.models.get(tag)

            if format == "bentoml":
                # Export as BentoML model
                export_path = output_dir / f"{model_name}-{bento_model.tag.version}.bentomodel"
                bentoml.models.export_model(tag, export_path)

            elif format == "sklearn":
                # Export raw sklearn model
                model = bentoml.sklearn.load_model(tag)
                export_path = output_dir / f"{model_name}-{bento_model.tag.version}.pkl"

                import joblib
                joblib.dump(model, export_path)

            elif format == "onnx":
                # Export as ONNX (requires skl2onnx)
                try:
                    from skl2onnx import convert_sklearn
                    from skl2onnx.common.data_types import FloatTensorType

                    model = bentoml.sklearn.load_model(tag)

                    # Assume 100 features (adjust based on actual model)
                    initial_type = [("float_input", FloatTensorType([None, 100]))]

                    onx = convert_sklearn(model, initial_types=initial_type)

                    export_path = output_dir / f"{model_name}-{bento_model.tag.version}.onnx"

                    with open(export_path, "wb") as f:
                        f.write(onx.SerializeToString())

                except ImportError:
                    logger.error("ONNX export requires skl2onnx: pip install skl2onnx")
                    raise

            else:
                raise ValueError(f"Unsupported export format: {format}")

            logger.info(f"Model exported to: {export_path}")
            return export_path

        except Exception as e:
            logger.error(f"Failed to export model: {e}")
            raise

    def get_best_model(
        self,
        isa: ISAType,
        target: TargetType,
        metric: str = "mae",
    ) -> Optional[dict]:
        """Find best model for ISA/target based on metric.

        Args:
            isa: ISA type
            target: Target type
            metric: Metric to use for selection (mae, r2, nrmse, etc.)

        Returns:
            Best model metadata dictionary or None if no models found
        """
        models = self.list_models(isa=isa, target=target)

        if not models:
            logger.warning(f"No models found for {isa.value}/{target.value}")
            return None

        # Filter out models without the metric
        valid_models = [
            m for m in models
            if m.get("metadata", {}).get(metric) is not None
        ]

        if not valid_models:
            logger.warning(f"No models with metric '{metric}' found")
            return None

        # Select best based on metric
        if metric in ["mae", "rmse", "mse", "mape", "nrmse", "nrmspe", "r2_pvalue", "correlation_pvalue"]:
            # Lower is better
            best = min(valid_models, key=lambda m: m["metadata"][metric])
        else:
            # Higher is better (r2, explained_variance, rel, correlation)
            best = max(valid_models, key=lambda m: m["metadata"][metric])

        logger.info(
            f"Best model for {isa.value}/{target.value}: {best['tag']} "
            f"({metric}={best['metadata'][metric]:.4f})"
        )

        return best

    def compare_models(
        self,
        isa: ISAType,
        target: TargetType,
        metrics: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        """Compare all models for ISA/target.

        Args:
            isa: ISA type
            target: Target type
            metrics: List of metrics to compare (default: all)

        Returns:
            DataFrame with model comparison
        """
        models = self.list_models(isa=isa, target=target)

        if not models:
            return pd.DataFrame()

        if metrics is None:
            metrics = ["mae", "rmse", "r2", "r2_pvalue", "nrmse", "nrmspe", "rel", "mape", "correlation"]

        records = []
        for model in models:
            metadata = model.get("metadata", {})

            record = {
                "version": model["version"],
                "tag": model["tag"],
                "created": model["creation_time"],
                "model_type": metadata.get("model_type", "unknown"),
                "num_features": metadata.get("num_features"),
                "training_time": metadata.get("training_time"),
            }

            # Add metrics
            for metric in metrics:
                record[metric] = metadata.get(metric)

            # Add hyperparameters summary (count of params)
            hyperparams = metadata.get("hyperparameters", {})
            if hyperparams:
                record["num_hyperparameters"] = len(hyperparams)

            records.append(record)

        df = pd.DataFrame(records)

        # Sort by mae (best first)
        if "mae" in df.columns:
            df = df.sort_values("mae")

        return df

    def delete_model(
        self,
        isa: ISAType,
        target: TargetType,
        version: Optional[str] = None,
    ) -> bool:
        """Delete model from BentoML store.

        Args:
            isa: ISA type
            target: Target type
            version: Specific version (if None, deletes all versions)

        Returns:
            True if successful
        """
        model_name = f"slidex-{isa.value}-{target.value}"

        try:
            if version:
                tag = f"{model_name}:{version}"
                bentoml.models.delete(tag)
                logger.info(f"Deleted model: {tag}")
            else:
                # Delete all versions
                models = self.list_models(isa=isa, target=target)
                for model in models:
                    bentoml.models.delete(model["tag"])
                    logger.info(f"Deleted model: {model['tag']}")

            return True

        except Exception as e:
            logger.error(f"Failed to delete model: {e}")
            return False


def create_bento_service(
    isa: ISAType,
    target: TargetType,
    version: Optional[str] = None,
) -> str:
    """Create BentoML service for model serving.

    Args:
        isa: ISA type
        target: Target type
        version: Model version (optional)

    Returns:
        BentoML service definition as string
    """
    model_name = f"slidex-{isa.value}-{target.value}"
    service_name = f"{model_name.replace('-', '_')}_service"

    tag = f"{model_name}:{version}" if version else f"{model_name}:latest"

    service_code = f'''
"""BentoML Service for {model_name}"""

import bentoml
import numpy as np
import pandas as pd
from bentoml.io import JSON, NumpyNdarray

# Load model
model_ref = bentoml.sklearn.get("{tag}")
model_runner = model_ref.to_runner()

# Create service
svc = bentoml.Service("{service_name}", runners=[model_runner])


@svc.api(input=JSON(), output=JSON())
async def predict(input_data: dict) -> dict:
    """Predict target metric from features.

    Args:
        input_data: Dictionary with "features" key containing feature array or list

    Returns:
        Dictionary with "prediction" key
    """
    features = input_data.get("features")

    if features is None:
        return {{"error": "Missing 'features' in input"}}

    # Convert to numpy array
    if isinstance(features, list):
        if isinstance(features[0], list):
            # Already 2D
            X = np.array(features)
        else:
            # 1D, reshape to 2D
            X = np.array([features])
    else:
        X = np.array(features)

    # Predict
    prediction = await model_runner.predict.async_run(X)

    return {{
        "prediction": prediction.tolist(),
        "isa": "{isa.value}",
        "target": "{target.value}",
        "model_version": "{version or 'latest'}",
    }}


@svc.api(input=JSON(), output=JSON())
async def predict_batch(input_data: dict) -> dict:
    """Batch prediction for multiple samples.

    Args:
        input_data: Dictionary with "features" key containing 2D feature array

    Returns:
        Dictionary with "predictions" key (list)
    """
    features = input_data.get("features")

    if features is None:
        return {{"error": "Missing 'features' in input"}}

    X = np.array(features)

    if X.ndim != 2:
        return {{"error": "Features must be 2D array for batch prediction"}}

    predictions = await model_runner.predict.async_run(X)

    return {{
        "predictions": predictions.tolist(),
        "num_samples": len(predictions),
        "isa": "{isa.value}",
        "target": "{target.value}",
        "model_version": "{version or 'latest'}",
    }}


@svc.api(input=JSON(), output=JSON())
def info() -> dict:
    """Get model information."""
    return {{
        "name": "{model_name}",
        "isa": "{isa.value}",
        "target": "{target.value}",
        "version": "{version or 'latest'}",
        "framework": "scikit-learn",
        "bentoml_version": bentoml.__version__,
    }}
'''

    return service_code


def build_bento(
    isa: ISAType,
    target: TargetType,
    version: Optional[str] = None,
    output_dir: Optional[Path] = None,
) -> Path:
    """Build Bento for deployment.

    Args:
        isa: ISA type
        target: Target type
        version: Model version (optional)
        output_dir: Output directory for Bento (optional)

    Returns:
        Path to built Bento
    """
    model_name = f"slidex-{isa.value}-{target.value}"
    service_name = f"{model_name.replace('-', '_')}_service"

    # Create temporary service file
    service_code = create_bento_service(isa, target, version)

    service_file = Path(f"/tmp/{service_name}.py")
    service_file.write_text(service_code)

    # Create bentofile.yaml
    bentofile_content = f'''
service: "{service_name}:svc"
labels:
  isa: "{isa.value}"
  target: "{target.value}"
  framework: "slidex-ml"
description: "SLIDE-x-ML model for {isa.value}/{target.value} prediction"
include:
  - "{service_name}.py"
python:
  packages:
    - scikit-learn>=1.5.1
    - numpy>=1.26.4
    - pandas>=2.2.3
'''

    bentofile = Path(f"/tmp/bentofile.yaml")
    bentofile.write_text(bentofile_content)

    # Build Bento
    logger.info(f"Building Bento for {model_name}...")

    try:
        import subprocess

        cmd = ["bentoml", "build", "-f", str(bentofile)]

        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--output", str(output_dir)])

        result = subprocess.run(cmd, cwd="/tmp", capture_output=True, text=True)

        if result.returncode != 0:
            logger.error(f"Bento build failed: {result.stderr}")
            raise RuntimeError(f"Bento build failed: {result.stderr}")

        logger.info(f"Bento built successfully")
        logger.info(result.stdout)

        # Parse output to get Bento path
        # Output format: "Successfully built Bento(tag="...") at ..."
        # Extract path from output

        return Path(output_dir) if output_dir else Path(".")

    finally:
        # Cleanup temp files
        service_file.unlink(missing_ok=True)
        bentofile.unlink(missing_ok=True)
