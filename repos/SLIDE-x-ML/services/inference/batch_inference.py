"""Batch Inference Service for SLIDE-x-ML.

Fast path: Extract features with SLIDE-x (no simulation) + Model prediction.
"""

import json
import logging
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from config.settings import ISAType, TargetType, get_settings
from services.inference.predictor import ModelPredictor
from services.ingestion import DataLoader

logger = logging.getLogger(__name__)


@dataclass
class SLIDEXInferenceConfig:
    """Configuration for SLIDE-x inference pipeline.

    Attributes:
        benchmark_folder: Path to benchmark functions (SLIDE-x-BENCH)
        opt_flags_arr: Compiler optimization flags (e.g., ["-O0", "-O2", "-O3"])
        opt_name_folder_arr: Folder names for each optimization level
        files: List of C files to process
        targets: List of target metrics to predict
        indexes: Benchmark indices to use
        simulations: Number of simulations per function
        functions: List of function names to analyze
        isa: ISA type (arm, atmega, leon3, riscv, thumb, artix7)
        input_gen: Enable input generation (0/1)
        gcov_exe: Enable GCov execution (0/1)
        framac_exe: Enable Frama-C execution (0/1)
        sim_exe: Enable simulator execution (0/1) - Should be 0 for fast inference
        parameters_json: Path to parameters.json for input ranges
        cmds_json: Path to cmds.json for simulator commands (optional)
    """

    benchmark_folder: str
    opt_flags_arr: list[str]
    opt_name_folder_arr: list[str]
    files: list[str]
    targets: list[str]
    indexes: list[int]
    simulations: int
    functions: list[str]
    isa: str
    input_gen: int = 1
    gcov_exe: int = 1
    framac_exe: int = 1
    sim_exe: int = 0  # Default: no simulation for fast inference
    parameters_json: Optional[str] = None
    cmds_json: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "benchmarkFolder": self.benchmark_folder,
            "optFlagsArr": self.opt_flags_arr,
            "optNameFolderArr": self.opt_name_folder_arr,
            "filess": self.files,
            "targets": self.targets,
            "indexes": self.indexes,
            "simulations": self.simulations,
            "functions": self.functions,
            "isa": self.isa,
            "InputGen": self.input_gen,
            "GCovExe": self.gcov_exe,
            "FramaCExe": self.framac_exe,
            "SimExe": self.sim_exe,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SLIDEXInferenceConfig":
        """Create config from dictionary."""
        return cls(
            benchmark_folder=data.get("benchmarkFolder", ""),
            opt_flags_arr=data.get("optFlagsArr", ["-O2"]),
            opt_name_folder_arr=data.get("optNameFolderArr", ["O2"]),
            files=data.get("filess", []),
            targets=data.get("targets", []),
            indexes=data.get("indexes", [0]),
            simulations=data.get("simulations", 1),
            functions=data.get("functions", []),
            isa=data.get("isa", "arm"),
            input_gen=data.get("InputGen", 1),
            gcov_exe=data.get("GCovExe", 1),
            framac_exe=data.get("FramaCExe", 1),
            sim_exe=data.get("SimExe", 0),
            parameters_json=data.get("parameters_json"),
            cmds_json=data.get("cmds_json"),
        )


class BatchInferenceService:
    """Orchestrate SLIDE-x feature extraction + ML model inference."""

    def __init__(self):
        self.settings = get_settings()
        self.predictor = ModelPredictor(use_cache=True)
        self.loader = DataLoader()

    def _prepare_slidex_config(
        self, config: SLIDEXInferenceConfig, output_dir: Path
    ) -> Path:
        """Prepare SLIDE-x configuration file.

        Args:
            config: Inference configuration
            output_dir: Output directory for config file

        Returns:
            Path to generated config file
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        config_file = output_dir / "inference_config.json"

        config_data = config.to_dict()

        with open(config_file, "w") as f:
            json.dump(config_data, f, indent=2)

        logger.info(f"Created SLIDE-x config: {config_file}")
        return config_file

    def _run_slidex_extraction(
        self,
        config: SLIDEXInferenceConfig,
        slidex_root: Path,
        output_dir: Path,
    ) -> Path:
        """Execute SLIDE-x feature extraction (without simulation).

        Args:
            config: Inference configuration
            slidex_root: Path to SLIDE-x installation
            output_dir: Output directory for results

        Returns:
            Path to extracted features CSV
        """
        logger.info("Starting SLIDE-x feature extraction (no simulation)...")

        # Prepare configuration
        config_file = self._prepare_slidex_config(config, output_dir)

        # Copy parameters.json if provided
        if config.parameters_json:
            params_src = Path(config.parameters_json)
            if params_src.exists():
                params_dst = slidex_root / "SLIDE-x-BENCH" / "parameters.json"
                params_dst.write_text(params_src.read_text())
                logger.info(f"Copied parameters.json to {params_dst}")

        # Execute SLIDE-x extraction
        launch_script = slidex_root / "launch.sh"

        if not launch_script.exists():
            raise FileNotFoundError(f"SLIDE-x launch script not found: {launch_script}")

        env = {
            "SLIDEX_CONFIG": str(config_file),
            "SLIDEX_RESULTS_DIR": str(output_dir / "features"),
            "InputGen": str(config.input_gen),
            "GCovExe": str(config.gcov_exe),
            "FramaCExe": str(config.framac_exe),
            "SimExe": str(config.sim_exe),
        }

        logger.info(f"Executing SLIDE-x with config: SimExe={config.sim_exe}")

        try:
            result = subprocess.run(
                ["/bin/bash", str(launch_script)],
                cwd=slidex_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=3600,  # 1 hour timeout
            )

            if result.returncode != 0:
                logger.error(f"SLIDE-x extraction failed: {result.stderr}")
                raise RuntimeError(f"SLIDE-x execution failed: {result.stderr}")

            logger.info("SLIDE-x feature extraction completed")

        except subprocess.TimeoutExpired:
            raise RuntimeError("SLIDE-x extraction timed out after 1 hour")

        # Find extracted features CSV
        features_dir = output_dir / "features"
        csv_files = list(features_dir.glob("**/*.csv"))

        if not csv_files:
            raise FileNotFoundError(f"No CSV features found in {features_dir}")

        # Return the most recent CSV file
        features_csv = max(csv_files, key=lambda p: p.stat().st_mtime)
        logger.info(f"Found extracted features: {features_csv}")

        return features_csv

    def _load_and_validate_features(
        self, features_csv: Path, isa: ISAType
    ) -> pd.DataFrame:
        """Load and validate extracted features.

        Args:
            features_csv: Path to features CSV file
            isa: ISA type

        Returns:
            Validated features DataFrame
        """
        logger.info(f"Loading features from {features_csv}")

        df = pd.read_csv(features_csv)
        logger.info(f"Loaded {len(df)} samples with {len(df.columns)} features")

        # Validate required columns based on ISA
        # TODO: Add ISA-specific validation

        return df

    def run_batch_inference(
        self,
        config: SLIDEXInferenceConfig,
        slidex_root: Path,
        output_dir: Path,
        model_version: Optional[str] = None,
    ) -> dict[str, Any]:
        """Run complete batch inference pipeline.

        Steps:
        1. Extract features using SLIDE-x (no simulation)
        2. Load trained models from MLflow
        3. Generate predictions for all targets
        4. Save results

        Args:
            config: Inference configuration
            slidex_root: Path to SLIDE-x installation
            output_dir: Output directory for results
            model_version: Specific model version (optional, defaults to Production)

        Returns:
            Dictionary with inference results and metadata
        """
        start_time = datetime.now()
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("=" * 80)
        logger.info("SLIDE-x Batch Inference Pipeline")
        logger.info("=" * 80)
        logger.info(f"ISA: {config.isa}")
        logger.info(f"Functions: {len(config.functions)}")
        logger.info(f"Targets: {config.targets}")
        logger.info(f"Optimization flags: {config.opt_flags_arr}")
        logger.info(f"Simulation: {'DISABLED' if config.sim_exe == 0 else 'ENABLED'}")

        try:
            # Step 1: Extract features with SLIDE-x
            features_csv = self._run_slidex_extraction(
                config=config,
                slidex_root=slidex_root,
                output_dir=output_dir,
            )

            # Step 2: Load and validate features
            isa_type = ISAType(config.isa)
            features_df = self._load_and_validate_features(features_csv, isa_type)

            # Step 3: Generate predictions for each target
            predictions = {}
            target_types = [TargetType(t) for t in config.targets]

            for target in target_types:
                logger.info(f"Generating predictions for target: {target.value}")

                try:
                    result = self.predictor.predict(
                        isa=isa_type,
                        target=target,
                        features=features_df,
                        version=model_version,
                        use_cache=False,  # Don't cache batch predictions
                    )

                    predictions[target.value] = {
                        "predictions": result["predictions"],
                        "model_version": result["model_version"],
                        "num_samples": result["num_samples"],
                    }

                    logger.info(
                        f"  ✓ {target.value}: {result['num_samples']} predictions (model v{result['model_version']})"
                    )

                except Exception as e:
                    logger.error(f"  ✗ {target.value}: Failed - {e}")
                    predictions[target.value] = {"error": str(e)}

            # Step 4: Create results DataFrame
            results_df = features_df.copy()

            for target_name, pred_data in predictions.items():
                if "error" not in pred_data:
                    results_df[f"{target_name}_predicted"] = pred_data["predictions"]

            # Step 5: Save results
            results_file = output_dir / f"inference_results_{config.isa}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            results_df.to_csv(results_file, index=False)
            logger.info(f"Saved results to: {results_file}")

            # Step 6: Generate summary
            execution_time = (datetime.now() - start_time).total_seconds()

            summary = {
                "status": "success",
                "isa": config.isa,
                "num_functions": len(config.functions),
                "num_samples": len(features_df),
                "num_targets": len(config.targets),
                "targets": config.targets,
                "predictions": predictions,
                "features_file": str(features_csv),
                "results_file": str(results_file),
                "execution_time_seconds": execution_time,
                "timestamp": datetime.now().isoformat(),
                "config": config.to_dict(),
            }

            # Save summary JSON
            summary_file = output_dir / "inference_summary.json"
            with open(summary_file, "w") as f:
                json.dump(summary, f, indent=2)

            logger.info("=" * 80)
            logger.info(f"Inference completed in {execution_time:.2f}s")
            logger.info(f"Processed {len(features_df)} samples across {len(config.targets)} targets")
            logger.info(f"Results saved to: {results_file}")
            logger.info("=" * 80)

            return summary

        except Exception as e:
            logger.error(f"Batch inference failed: {e}", exc_info=True)

            error_summary = {
                "status": "failed",
                "error": str(e),
                "isa": config.isa,
                "timestamp": datetime.now().isoformat(),
            }

            return error_summary

    def run_inference_from_features(
        self,
        features_csv: Path,
        isa: str,
        targets: list[str],
        output_dir: Path,
        model_version: Optional[str] = None,
    ) -> dict[str, Any]:
        """Run inference from pre-extracted features CSV.

        Use this when features are already extracted and you only need predictions.

        Args:
            features_csv: Path to features CSV file
            isa: ISA type
            targets: List of target metrics to predict
            output_dir: Output directory for results
            model_version: Specific model version (optional)

        Returns:
            Dictionary with inference results
        """
        logger.info("Running inference from pre-extracted features")

        isa_type = ISAType(isa)
        features_df = self._load_and_validate_features(features_csv, isa_type)

        target_types = [TargetType(t) for t in targets]

        predictions = {}
        for target in target_types:
            try:
                result = self.predictor.predict(
                    isa=isa_type,
                    target=target,
                    features=features_df,
                    version=model_version,
                )
                predictions[target.value] = result
            except Exception as e:
                logger.error(f"Prediction failed for {target.value}: {e}")
                predictions[target.value] = {"error": str(e)}

        # Save results
        results_df = features_df.copy()
        for target_name, pred_data in predictions.items():
            if "predictions" in pred_data:
                results_df[f"{target_name}_predicted"] = pred_data["predictions"]

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        results_file = output_dir / f"inference_results_{isa}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        results_df.to_csv(results_file, index=False)

        return {
            "status": "success",
            "isa": isa,
            "num_samples": len(features_df),
            "targets": targets,
            "predictions": predictions,
            "results_file": str(results_file),
            "timestamp": datetime.now().isoformat(),
        }
