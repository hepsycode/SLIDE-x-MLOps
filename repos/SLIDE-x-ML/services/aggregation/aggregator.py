"""Data Aggregator for SLIDE-x raw simulation outputs.

This module handles the aggregation pipeline:
1. Execute SLIDE-x simulations (launch.sh)
2. Aggregate sparse data from SLIDE-x-AGGR
3. Clean and consolidate data
4. Split into Train/Test and Ground Truth sets
5. Save to raw storage for ML pipeline
"""

import logging
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from config.settings import ISAType, get_settings

logger = logging.getLogger(__name__)


class DataAggregator:
    """Aggregate and clean SLIDE-x simulation data."""

    def __init__(self):
        self.settings = get_settings()

        # Paths
        self.slidex_root = Path("/SLIDE-x")
        self.slidex_aggr = Path("/SLIDE-x/SLIDE-x-AGGR")
        # Notebooks are in slidex-ingestion container
        self.ingestion_notebooks = Path("/repos/SLIDE-x-ML/SLIDE-x-00-Ingestion/Collect_Raw_Data_AND_Clean")

    def run_slidex_simulation(
        self,
        isa: ISAType,
        benchmark: str = "CHStone",
    ) -> bool:
        """Execute SLIDE-x simulation using launch.sh.

        Args:
            isa: ISA type to simulate
            benchmark: Benchmark suite to use (default: CHStone)

        Returns:
            True if simulation completed successfully
        """
        logger.info(f"Starting SLIDE-x simulation for {isa.value} / {benchmark}")

        launch_script = self.slidex_root / "launch.sh"

        if not launch_script.exists():
            logger.error(f"launch.sh not found at {launch_script}")
            return False

        try:
            # Execute launch.sh in the dedicated slidex-ingestion container
            # This container has all required tools (frama-c, tkinter, etc.)
            cmd = [
                "docker", "exec",
                "slidex-ingestion",
                "bash", "/SLIDE-x/launch.sh"
            ]

            logger.info(f"Executing simulation in slidex-ingestion container")
            logger.info(f"Command: {' '.join(cmd)}")

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=7200,  # 2 hours timeout
            )

            if result.returncode == 0:
                logger.info("✓ SLIDE-x simulation completed successfully")
                logger.info(f"Output saved to: {self.slidex_aggr}")
                return True
            else:
                logger.error(f"SLIDE-x simulation failed with return code {result.returncode}")
                logger.error(f"STDOUT: {result.stdout}")
                logger.error(f"STDERR: {result.stderr}")
                return False

        except subprocess.TimeoutExpired:
            logger.error("SLIDE-x simulation timed out after 2 hours")
            return False
        except Exception as e:
            logger.error(f"Error executing SLIDE-x simulation: {e}")
            return False

    def execute_notebook(self, notebook_path: Path) -> bool:
        """Execute a Jupyter notebook using papermill in slidex-ingestion container.

        Args:
            notebook_path: Path to notebook file (in slidex-ingestion container)

        Returns:
            True if execution succeeded
        """
        try:
            # Output notebook with timestamp
            output_path = notebook_path.parent / f"{notebook_path.stem}_executed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.ipynb"

            logger.info(f"Executing notebook in slidex-ingestion container: {notebook_path.name}")

            # Execute notebook using papermill in slidex-ingestion container
            cmd = [
                "docker", "exec",
                "slidex-ingestion",
                "papermill",
                str(notebook_path),
                str(output_path),
                "--kernel", "python3"
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=1800,  # 30 minutes timeout per notebook
            )

            if result.returncode == 0:
                logger.info(f"✓ Notebook executed: {notebook_path.name}")
                return True
            else:
                logger.error(f"Notebook execution failed: {notebook_path.name}")
                logger.error(f"STDOUT: {result.stdout}")
                logger.error(f"STDERR: {result.stderr}")
                return False

        except subprocess.TimeoutExpired:
            logger.error(f"Notebook execution timed out: {notebook_path.name}")
            return False
        except Exception as e:
            logger.error(f"Error executing notebook {notebook_path.name}: {e}")
            return False

    def aggregate_data(self, isa: ISAType) -> bool:
        """Aggregate sparse SLIDE-x data using the notebook pipeline.

        Executes notebooks in order:
        1. SLIDE-x-AGGR-01_Pre-Input_CSV-RangeDefinition.ipynb
        2. SLIDE-x-AGGR-02_Pre-Input_CSV_CreateMatrixRange.ipynb
        3. SLIDE-x-AGGR-03_Pre_Input_CSV-ParserFile-Area-HW.ipynb
        4. SLIDE-x-AGGR-04_CreateTotalParameterMatrix.ipynb

        Args:
            isa: ISA type to aggregate

        Returns:
            True if aggregation succeeded
        """
        logger.info(f"Starting data aggregation for {isa.value}")

        # Check if SLIDE-x-AGGR has data
        if not self.slidex_aggr.exists():
            logger.error(f"SLIDE-x-AGGR directory not found: {self.slidex_aggr}")
            return False

        # Notebook execution order
        notebooks = [
            "SLIDE-x-AGGR-01_Pre-Input_CSV-RangeDefinition.ipynb",
            "SLIDE-x-AGGR-02_Pre-Input_CSV_CreateMatrixRange.ipynb",
            "SLIDE-x-AGGR-03_Pre_Input_CSV-ParserFile-Area-HW.ipynb",
            "SLIDE-x-AGGR-04_CreateTotalParameterMatrix.ipynb",
        ]

        for notebook_name in notebooks:
            notebook_path = self.ingestion_notebooks / notebook_name

            # Execute notebook in slidex-ingestion container
            # (notebook existence check happens during execution)
            logger.info(f"Executing notebook: {notebook_name}")
            success = self.execute_notebook(notebook_path)
            if not success:
                logger.error(f"Aggregation failed at notebook: {notebook_name}")
                return False

        logger.info("✓ Data aggregation completed")
        return True

    def split_train_test_gt(
        self,
        isa: ISAType,
        output_dir: Path,
        train_test_ratio: float = 0.8,
        gt_ratio: float = 0.2,
    ) -> dict[str, Path]:
        """Split aggregated data into Train/Test and Ground Truth sets.

        Args:
            isa: ISA type
            output_dir: Output directory for split data
            train_test_ratio: Ratio for train/test split (default: 0.8)
            gt_ratio: Ratio for ground truth set (default: 0.2)

        Returns:
            Dictionary with paths to train_test and ground_truth files
        """
        logger.info(f"Splitting data for {isa.value}")

        # Find aggregated data file
        # TODO: Update this path based on where notebooks save output
        aggregated_file = self.slidex_aggr / f"{isa.value}_aggregated.csv"

        if not aggregated_file.exists():
            logger.error(f"Aggregated data not found: {aggregated_file}")
            raise FileNotFoundError(f"No aggregated data for {isa.value}")

        # Load data
        df = pd.read_csv(aggregated_file)
        logger.info(f"Loaded {len(df)} samples from aggregated data")

        # Shuffle
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        # Calculate split indices
        n_total = len(df)
        n_gt = int(n_total * gt_ratio)
        n_train_test = n_total - n_gt

        # Split
        df_ground_truth = df[:n_gt]
        df_train_test = df[n_gt:]

        # Save files
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        train_test_path = output_dir / f"{isa.value}_train_test.csv"
        gt_path = output_dir / f"{isa.value}_ground_truth.csv"

        df_train_test.to_csv(train_test_path, index=False)
        df_ground_truth.to_csv(gt_path, index=False)

        logger.info(f"✓ Split completed:")
        logger.info(f"  Train/Test: {len(df_train_test)} samples → {train_test_path}")
        logger.info(f"  Ground Truth: {len(df_ground_truth)} samples → {gt_path}")

        return {
            "train_test": train_test_path,
            "ground_truth": gt_path,
        }

    def save_to_raw_storage(
        self,
        isa: ISAType,
        train_test_path: Path,
        gt_path: Path,
    ) -> dict[str, Path]:
        """Save processed data to raw storage directory.

        Args:
            isa: ISA type
            train_test_path: Path to train/test data
            gt_path: Path to ground truth data

        Returns:
            Dictionary with paths to saved files
        """
        logger.info(f"Saving data to raw storage for {isa.value}")

        # Raw storage directory (MinIO will pick up from here)
        raw_dir = Path(f"/app/data/raw/{isa.value}")
        raw_dir.mkdir(parents=True, exist_ok=True)

        # Copy files
        import shutil

        raw_train_test = raw_dir / f"{isa.value}_train_test.csv"
        raw_gt = raw_dir / f"{isa.value}_ground_truth.csv"

        shutil.copy(train_test_path, raw_train_test)
        shutil.copy(gt_path, raw_gt)

        logger.info(f"✓ Data saved to raw storage:")
        logger.info(f"  Train/Test: {raw_train_test}")
        logger.info(f"  Ground Truth: {raw_gt}")

        return {
            "train_test": raw_train_test,
            "ground_truth": raw_gt,
        }

    def run_full_pipeline(
        self,
        isa: ISAType,
        benchmark: str = "CHStone",
        skip_simulation: bool = False,
        skip_aggregation: bool = False,
    ) -> bool:
        """Execute complete data preparation pipeline.

        Pipeline steps:
        1. Run SLIDE-x simulation (launch.sh)
        2. Aggregate sparse data
        3. Split train/test and GT
        4. Save to raw storage

        Args:
            isa: ISA type
            benchmark: Benchmark suite
            skip_simulation: Skip simulation step (use existing data)
            skip_aggregation: Skip aggregation step (use existing aggregated data)

        Returns:
            True if pipeline completed successfully
        """
        logger.info("="*80)
        logger.info("SLIDE-x Data Preparation Pipeline")
        logger.info("="*80)
        logger.info(f"ISA: {isa.value}")
        logger.info(f"Benchmark: {benchmark}")
        logger.info("="*80)

        try:
            # Step 1: Run simulation
            if not skip_simulation:
                logger.info("\n[1/4] Running SLIDE-x simulation...")
                if not self.run_slidex_simulation(isa, benchmark):
                    logger.error("Simulation failed")
                    return False
            else:
                logger.info("\n[1/4] Skipping simulation (using existing data)")

            # Step 2: Aggregate data
            if not skip_aggregation:
                logger.info("\n[2/4] Aggregating sparse data...")
                if not self.aggregate_data(isa):
                    logger.warning("Automatic aggregation failed - please run notebooks manually")
                    logger.info("Notebooks location: /SLIDE-x-Ingestion/Collect_Raw_Data_AND_Clean")
                    return False
            else:
                logger.info("\n[2/4] Skipping aggregation (using existing aggregated data)")

            # Step 3: Split data
            logger.info("\n[3/4] Splitting train/test and ground truth...")
            temp_dir = Path("/app/data/temp_split")
            split_files = self.split_train_test_gt(isa, temp_dir)

            # Step 4: Save to raw storage
            logger.info("\n[4/4] Saving to raw storage...")
            raw_files = self.save_to_raw_storage(
                isa,
                split_files["train_test"],
                split_files["ground_truth"],
            )

            logger.info("\n" + "="*80)
            logger.info("✓ Pipeline completed successfully!")
            logger.info("="*80)
            logger.info("Data ready for ML training pipeline:")
            logger.info(f"  - {raw_files['train_test']}")
            logger.info(f"  - {raw_files['ground_truth']}")
            logger.info("="*80)

            return True

        except Exception as e:
            logger.error(f"\n❌ Pipeline failed: {e}")
            import traceback
            traceback.print_exc()
            return False
