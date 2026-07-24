#!/usr/bin/env python3
"""Helper script to serve BentoML models via HTTP API (BentoML 1.4 compatible).

Usage:
    python serve_model.py arm clockCycles [--port 3000] [--version latest]
"""

import argparse
import sys
import os
import tempfile
import subprocess
from pathlib import Path

import bentoml


def create_service_file(isa: str, target: str, version: str = "latest") -> Path:
    """Create a temporary BentoML service file for the specified model."""

    model_name = f"slidex-{isa}-{target}"
    tag = f"{model_name}:{version}"

    print(f"Loading model: {tag}")

    try:
        model_ref = bentoml.sklearn.get(tag)
    except bentoml.exceptions.NotFound:
        print(f"Error: Model not found: {tag}")
        print("\nAvailable models:")
        for m in bentoml.models.list():
            if m.tag.name.startswith("slidex-"):
                print(f"  - {m.tag}")
        sys.exit(1)

    print(f"✓ Model loaded: {model_ref.tag}")

    # Create temporary service file
    service_code = f'''"""BentoML service for {model_name}"""
import bentoml
import numpy as np
from typing import Dict, List, Any
from pydantic import BaseModel

model_ref = bentoml.sklearn.get("{tag}")
model = bentoml.sklearn.load_model("{tag}")

class PredictInput(BaseModel):
    """Input model for single prediction."""
    features: List[float]

class BatchPredictInput(BaseModel):
    """Input model for batch prediction."""
    features: List[List[float]]

@bentoml.service(
    name="{model_name.replace('-', '_')}_service",
    resources={{"cpu": "2"}},
)
class SLIDExService:
    """SLIDE-x-ML prediction service for {isa}/{target}."""

    def __init__(self):
        self.model = model
        self.model_ref = model_ref
        self.isa = "{isa}"
        self.target = "{target}"
        self.metadata = model_ref.info.metadata if model_ref.info else {{}}

    @bentoml.api
    def predict(self, input_data: PredictInput) -> Dict[str, Any]:
        """Single prediction endpoint.

        Args:
            input_data: Input with features list

        Returns:
            Dictionary with prediction and metadata
        """
        # Convert to numpy array (ensure 2D for sklearn)
        X = np.array([input_data.features])

        # Make prediction
        prediction = self.model.predict(X)

        return {{
            "prediction": prediction.tolist(),
            "isa": self.isa,
            "target": self.target,
            "model_version": str(self.model_ref.tag.version),
            "model_type": self.metadata.get("model_type"),
            "metrics": {{
                "mae": self.metadata.get("mae"),
                "r2": self.metadata.get("r2"),
                "rel": self.metadata.get("rel"),
            }},
        }}

    @bentoml.api
    def predict_batch(self, input_data: BatchPredictInput) -> Dict[str, Any]:
        """Batch prediction endpoint.

        Args:
            input_data: Input with 2D features array

        Returns:
            Dictionary with predictions and metadata
        """
        X = np.array(input_data.features)

        if X.ndim != 2:
            return {{"error": "Features must be 2D array for batch prediction"}}

        # Make predictions
        predictions = self.model.predict(X)

        return {{
            "predictions": predictions.tolist(),
            "num_samples": len(predictions),
            "isa": self.isa,
            "target": self.target,
            "model_version": str(self.model_ref.tag.version),
            "model_type": self.metadata.get("model_type"),
            "metrics": {{
                "mae": self.metadata.get("mae"),
                "r2": self.metadata.get("r2"),
                "rel": self.metadata.get("rel"),
            }},
        }}

    @bentoml.api
    def info(self) -> Dict[str, Any]:
        """Get model information."""
        return {{
            "name": "{model_name}",
            "tag": str(self.model_ref.tag),
            "isa": self.isa,
            "target": self.target,
            "version": str(self.model_ref.tag.version),
            "framework": "scikit-learn",
            "metrics": {{
                "mae": self.metadata.get("mae"),
                "r2": self.metadata.get("r2"),
                "r2_pvalue": self.metadata.get("r2_pvalue"),
                "rmse": self.metadata.get("rmse"),
                "nrmse": self.metadata.get("nrmse"),
                "nrmspe": self.metadata.get("nrmspe"),
                "rel": self.metadata.get("rel"),
                "mape": self.metadata.get("mape"),
                "correlation": self.metadata.get("correlation"),
                "correlation_pvalue": self.metadata.get("correlation_pvalue"),
            }},
            "num_features": self.metadata.get("num_features"),
            "top_features": self.metadata.get("top_features"),
            "hyperparameters": self.metadata.get("hyperparameters"),
            "model_type": self.metadata.get("model_type"),
            "training_time": self.metadata.get("training_time"),
            "bentoml_version": bentoml.__version__,
        }}

    @bentoml.api
    def health(self) -> Dict[str, str]:
        """Health check endpoint."""
        return {{
            "status": "healthy",
            "model": "{model_name}",
            "version": str(self.model_ref.tag.version),
        }}
'''

    # Write to temporary file
    temp_dir = tempfile.mkdtemp(prefix="bentoml_service_")
    service_path = Path(temp_dir) / "service.py"
    service_path.write_text(service_code)

    print(f"✓ Service file created: {service_path}")

    return service_path


def main():
    parser = argparse.ArgumentParser(description="Serve SLIDE-x-ML model via BentoML")
    parser.add_argument("isa", help="ISA type (arm, atmega, leon3, riscv, thumb, artix7)")
    parser.add_argument("target", help="Target metric (clockCycles, text, data, etc.)")
    parser.add_argument("--version", default="latest", help="Model version (default: latest)")
    parser.add_argument("--port", type=int, default=3000, help="Server port (default: 3000)")
    parser.add_argument("--host", default="0.0.0.0", help="Server host (default: 0.0.0.0)")

    args = parser.parse_args()

    # Create service file
    service_path = create_service_file(args.isa, args.target, args.version)

    # Start server
    print(f"\n{'='*80}")
    print(f"Starting BentoML server for {args.isa}/{args.target}")
    print(f"{'='*80}")
    print(f"Server: http://{args.host}:{args.port}")
    print(f"Endpoints:")
    print(f"  POST /predict         - Single prediction")
    print(f"  POST /predict_batch   - Batch predictions")
    print(f"  POST /info            - Model information")
    print(f"  POST /health          - Health check")
    print(f"{'='*80}\n")

    # Serve using bentoml serve command
    service_spec = f"{service_path.stem}:SLIDExService"
    cmd = [
        "bentoml", "serve",
        service_spec,
        "--host", args.host,
        "--port", str(args.port),
        "--working-dir", str(service_path.parent),
    ]

    print(f"Command: {' '.join(cmd)}\n")

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n\nServer stopped by user")
    except subprocess.CalledProcessError as e:
        print(f"\nError starting server: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
