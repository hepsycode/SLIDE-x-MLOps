"""Notebook-based Data Aggregator for SLIDE-x.

This module executes the aggregation notebooks in the slidex-ingestion container
and uploads the final results to MinIO.

Pipeline:
1. Execute 4 aggregation notebooks in slidex-ingestion container
2. Read TotalParameterMatrix.csv output
3. Split into train_test and ground_truth sets
4. Upload to MinIO bucket 'raw'
"""

import logging
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from minio import Minio

from config.settings import ISAType, get_settings

logger = logging.getLogger(__name__)


class NotebookAggregator:
    """Execute notebooks and upload aggregated data to MinIO."""

    def __init__(self):
        self.settings = get_settings()

        # Paths in slidex-ingestion container
        self.notebook_dir = Path("/repos/SLIDE-x-ML/SLIDE-x-00-Ingestion/Collect_Raw_Data_AND_Clean")
        self.dataset_dir = self.notebook_dir / "dataset"

        # MinIO client
        self.minio_client = Minio(
            self.settings.minio.endpoint,
            access_key=self.settings.minio.access_key,
            secret_key=self.settings.minio.secret_key,
            secure=False
        )

    def execute_notebook(self, notebook_name: str, isa: ISAType, parameters: Optional[dict] = None) -> bool:
        """Execute a Jupyter notebook using papermill in slidex-ingestion container.

        Args:
            notebook_name: Name of notebook file
            isa: ISA type for parameter injection
            parameters: Optional dict of parameters to inject into notebook

        Returns:
            True if execution succeeded
        """
        try:
            notebook_path = self.notebook_dir / notebook_name
            output_path = self.notebook_dir / f"{Path(notebook_name).stem}_executed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.ipynb"

            logger.info(f"Executing notebook: {notebook_name}")

            # Always inject ISA-specific paths
            # Map ISA to device list (SW ISAs use their name, HW uses "Bambu")
            if isa == ISAType.ARTIX7:
                device_name = "Bambu"
                data_types = ["float", "double"]  # HW uses floating point
                # HW simulation data directory
                path_ref = "/root/SLIDE-x/SLIDE-x-AGGR/KERNEL_DECIMAL"
                path_ref_name = "xc7a100t-1csg324-Artix-7-200-MHz-KERNEL-DECIMAL-"
            else:
                # SW ISAs: arm, atmega, leon3, riscv, thumb
                # Map to exact device names used in simulation
                device_map = {
                    ISAType.ARM: "Arm",
                    ISAType.ATMEGA: "Atmega328p",
                    ISAType.LEON3: "Leon3",
                    ISAType.RISCV: "RiscV",
                    ISAType.THUMB: "Thumb",
                }
                device_name = device_map.get(isa, isa.value.capitalize())
                # KERNEL_DECIMAL uses float/double (not integers)
                data_types = ["float", "double"]
                # SW simulation data directory (ISA-specific subdirectory)
                path_ref = f"/root/SLIDE-x/SLIDE-x-AGGR/KERNEL_DECIMAL_{device_name.upper()}"
                path_ref_name = f"{device_name}-"

            # Check if data directory exists
            check_cmd = ["docker", "exec", "slidex-ingestion", "test", "-d", path_ref]
            result = subprocess.run(check_cmd, capture_output=True)
            if result.returncode != 0:
                logger.warning(f"Data directory not found: {path_ref}")
                logger.warning(f"Make sure simulation has been run for {isa.value}")

            # Create YAML parameter file for papermill
            import yaml
            param_file = self.notebook_dir / f"params_{isa.value}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.yaml"
            param_dict = {
                "path_ref": path_ref,
                "path_ref_name": path_ref_name,
                "listD": [device_name],  # Python list will be serialized correctly
                "listDT": data_types,     # Python list will be serialized correctly
            }

            # Merge with any additional parameters
            if parameters:
                param_dict.update(parameters)

            # Write parameter file in container
            yaml_content = yaml.dump(param_dict)
            write_cmd = [
                "docker", "exec", "-i", "slidex-ingestion",
                "bash", "-c", f"cat > {param_file}"
            ]
            subprocess.run(write_cmd, input=yaml_content.encode(), check=True)

            # Build papermill command with parameter file
            cmd = [
                "docker", "exec",
                "slidex-ingestion",
                "papermill",
                str(notebook_path),
                str(output_path),
                "--kernel", "python3",
                "-f", str(param_file)  # Use parameter file
            ]

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=1800,  # 30 minutes timeout per notebook
            )

            # Clean up parameter file
            subprocess.run(["docker", "exec", "slidex-ingestion", "rm", "-f", str(param_file)])

            if result.returncode == 0:
                logger.info(f"✓ Notebook executed: {notebook_name}")
                return True
            else:
                logger.error(f"Notebook execution failed: {notebook_name}")
                logger.error(f"STDOUT: {result.stdout}")
                logger.error(f"STDERR: {result.stderr}")
                return False

        except subprocess.TimeoutExpired:
            logger.error(f"Notebook execution timed out: {notebook_name}")
            return False
        except Exception as e:
            logger.error(f"Error executing notebook {notebook_name}: {e}")
            return False

    def run_aggregation_pipeline(self, isa: ISAType) -> bool:
        """Execute all 4 aggregation notebooks in sequence.

        Args:
            isa: ISA type to aggregate

        Returns:
            True if all notebooks executed successfully
        """
        logger.info(f"Starting notebook aggregation pipeline for {isa.value}")

        # Notebook execution order
        notebooks = [
            "SLIDE-x-AGGR-01_Pre-Input_CSV-RangeDefinition.ipynb",
            "SLIDE-x-AGGR-02_Pre-Input_CSV_CreateMatrixRange.ipynb",
            "SLIDE-x-AGGR-03_Pre_Input_CSV-ParserFile-Area-HW.ipynb",
            "SLIDE-x-AGGR-04_CreateTotalParameterMatrix.ipynb",
        ]

        for i, notebook_name in enumerate(notebooks):
            logger.info(f"Executing notebook: {notebook_name}")
            success = self.execute_notebook(notebook_name, isa)
            if not success:
                # Notebook 4 may "fail" at post-processing cells but still create the output file
                if i == 3:  # Fourth notebook (index 3)
                    logger.warning(f"Notebook {notebook_name} failed, but checking if output exists...")
                    # Check if TotalParameterMatrix.csv was created
                    check_cmd = ["docker", "exec", "slidex-ingestion", "test", "-f", "/root/SLIDE-x/TotalParameterMatrix.csv"]
                    result = subprocess.run(check_cmd, capture_output=True)
                    if result.returncode == 0:
                        logger.info("✓ TotalParameterMatrix.csv exists, considering notebook successful")
                        continue  # Continue to next iteration
                logger.error(f"Aggregation failed at notebook: {notebook_name}")
                return False

        logger.info("✓ All notebooks executed successfully")
        return True

    def read_aggregated_data(self, isa: ISAType) -> pd.DataFrame:
        """Read TotalParameterMatrix.csv from slidex-ingestion container.

        Args:
            isa: ISA type

        Returns:
            DataFrame with aggregated data
        """
        logger.info(f"Reading aggregated data for {isa.value}")

        # Copy file from container to local temp
        # File is saved in /root/SLIDE-x/ (container WORKDIR), not in dataset/
        temp_file = Path("/tmp/TotalParameterMatrix.csv")

        cmd = [
            "docker", "cp",
            "slidex-ingestion:/root/SLIDE-x/TotalParameterMatrix.csv",
            str(temp_file)
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            raise FileNotFoundError(f"Failed to read TotalParameterMatrix.csv: {result.stderr}")

        # Read CSV
        df = pd.read_csv(temp_file, sep=';')

        # Filter by ISA (DEVICE column)
        # Map ISA enum to actual device names in the CSV
        device_map = {
            ISAType.ARM: "Arm",
            ISAType.ATMEGA: "Atmega328p",
            ISAType.LEON3: "Leon3",
            ISAType.RISCV: "RiscV",
            ISAType.THUMB: "Thumb",
            ISAType.ARTIX7: "Bambu",  # HW ISA uses Bambu as device name
        }
        device_name = device_map.get(isa, isa.value.capitalize())

        df_isa = df[df['DEVICE'] == device_name].copy()

        logger.info(f"Loaded {len(df_isa)} samples for {isa.value} (device={device_name})")

        # Clean up temp file
        temp_file.unlink()

        return df_isa

    def split_train_test_gt(
        self,
        df: pd.DataFrame,
        isa: ISAType,
        train_test_ratio: float = 0.8,
        gt_ratio: float = 0.2,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split aggregated data into Train/Test and Ground Truth sets.

        Args:
            df: Aggregated DataFrame
            isa: ISA type
            train_test_ratio: Ratio for train/test split (default: 0.8)
            gt_ratio: Ratio for ground truth set (default: 0.2)

        Returns:
            Tuple of (train_test_df, ground_truth_df)
        """
        logger.info(f"Splitting data for {isa.value}")

        # Shuffle
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        # Calculate split indices
        n_total = len(df)
        n_gt = int(n_total * gt_ratio)

        # Split
        df_ground_truth = df[:n_gt]
        df_train_test = df[n_gt:]

        logger.info(f"✓ Split completed:")
        logger.info(f"  Train/Test: {len(df_train_test)} samples")
        logger.info(f"  Ground Truth: {len(df_ground_truth)} samples")

        return df_train_test, df_ground_truth

    def split_by_function(
        self,
        df: pd.DataFrame,
        ground_truth_functions: Optional[list[str]] = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split data by FUNCTION column (deterministic split).

        Instead of random 80/20 split, uses specific FUNCTION values
        to create ground truth set. Remaining rows form train/test.

        Args:
            df: Merged DataFrame with FUNCTION column
            ground_truth_functions: List of function names for GT
                (default: ["bfs", "cnt", "fac", "insertionsort"])

        Returns:
            Tuple of (train_test_df, ground_truth_df)
        """
        if ground_truth_functions is None:
            ground_truth_functions = ["bfs", "cnt", "fac", "insertionsort"]

        ground_truth_df = df[df["FUNCTION"].isin(ground_truth_functions)].copy()
        train_test_df = df[~df["FUNCTION"].isin(ground_truth_functions)].copy()

        logger.info(f"FUNCTION-based split:")
        logger.info(f"  Train/Test: {len(train_test_df)} rows ({len(train_test_df['FUNCTION'].unique())} functions)")
        logger.info(f"  Ground Truth: {len(ground_truth_df)} rows ({len(ground_truth_df['FUNCTION'].unique())} functions)")

        return train_test_df, ground_truth_df

    def upload_to_minio(
        self,
        isa: ISAType,
        train_test_df: pd.DataFrame,
        gt_df: pd.DataFrame,
    ) -> dict[str, str]:
        """Upload train/test and GT data to MinIO bucket 'raw'.

        Args:
            isa: ISA type
            train_test_df: Train/test DataFrame
            gt_df: Ground truth DataFrame

        Returns:
            Dictionary with MinIO object paths
        """
        logger.info(f"Uploading data to MinIO for {isa.value}")

        # Ensure bucket exists
        bucket_name = "raw"
        if not self.minio_client.bucket_exists(bucket_name):
            self.minio_client.make_bucket(bucket_name)
            logger.info(f"Created bucket: {bucket_name}")

        # Save DataFrames to temporary CSV files
        import tempfile

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            train_test_path = Path(f.name)
            train_test_df.to_csv(train_test_path, index=False)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            gt_path = Path(f.name)
            gt_df.to_csv(gt_path, index=False)

        # Determine benchmark name based on ISA
        if isa == ISAType.ARTIX7:
            benchmark_name = "KERNEL_DECIMAL"
        else:
            # SW ISAs: construct benchmark name with device
            device_map = {
                ISAType.ARM: "ARM",
                ISAType.ATMEGA: "ATMEGA328P",
                ISAType.LEON3: "LEON3",
                ISAType.RISCV: "RISCV",
                ISAType.THUMB: "THUMB",
            }
            device_suffix = device_map.get(isa, isa.value.upper())
            benchmark_name = f"KERNEL_DECIMAL_{device_suffix}"

        # Create folder structure: {isa}/{benchmark}/{timestamp}/
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        train_test_object = f"{isa.value}/{benchmark_name}/{timestamp}/{isa.value}_train_test.csv"
        gt_object = f"{isa.value}/{benchmark_name}/{timestamp}/{isa.value}_ground_truth.csv"

        self.minio_client.fput_object(
            bucket_name,
            train_test_object,
            str(train_test_path),
        )

        self.minio_client.fput_object(
            bucket_name,
            gt_object,
            str(gt_path),
        )

        logger.info(f"✓ Data uploaded to MinIO:")
        logger.info(f"  Benchmark: {benchmark_name}")
        logger.info(f"  Timestamp: {timestamp}")
        logger.info(f"  Train/Test: s3://{bucket_name}/{train_test_object}")
        logger.info(f"  Ground Truth: s3://{bucket_name}/{gt_object}")

        # Clean up temp files
        train_test_path.unlink()
        gt_path.unlink()

        return {
            "train_test": f"s3://{bucket_name}/{train_test_object}",
            "ground_truth": f"s3://{bucket_name}/{gt_object}",
            "benchmark": benchmark_name,
            "timestamp": timestamp,
        }

    def cleanup_executed_notebooks(self):
        """Remove executed notebooks from the notebook directory."""
        try:
            import glob
            pattern = str(self.notebook_dir / "*_executed_*.ipynb")

            # Use docker exec to find and remove executed notebooks
            cmd = [
                "docker", "exec", "slidex-ingestion",
                "sh", "-c",
                f"rm -f {self.notebook_dir}/*_executed_*.ipynb"
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)

            if result.returncode == 0:
                logger.info("✓ Cleaned up executed notebooks")
            else:
                logger.warning(f"Failed to cleanup notebooks: {result.stderr}")

        except Exception as e:
            logger.warning(f"Error during notebook cleanup: {e}")

    def run_full_pipeline(self, isa: ISAType) -> bool:
        """Execute complete aggregation and upload pipeline.

        Pipeline steps:
        1. Execute aggregation notebooks
        2. Read TotalParameterMatrix.csv
        3. Split train/test and GT
        4. Upload to MinIO bucket 'raw'
        5. Cleanup executed notebooks

        Args:
            isa: ISA type

        Returns:
            True if pipeline completed successfully
        """
        logger.info("="*80)
        logger.info("SLIDE-x Notebook Aggregation Pipeline")
        logger.info("="*80)
        logger.info(f"ISA: {isa.value}")
        logger.info("="*80)

        try:
            # Step 1: Execute notebooks
            logger.info("\n[1/4] Executing aggregation notebooks...")
            if not self.run_aggregation_pipeline(isa):
                logger.error("Notebook execution failed")
                # Cleanup even on failure
                self.cleanup_executed_notebooks()
                return False

            # Step 2: Read aggregated data
            logger.info("\n[2/4] Reading aggregated data...")
            df = self.read_aggregated_data(isa)

            # Step 3: Split data
            logger.info("\n[3/4] Splitting train/test and ground truth...")
            train_test_df, gt_df = self.split_train_test_gt(df, isa)

            # Step 4: Upload to MinIO
            logger.info("\n[4/4] Uploading to MinIO...")
            minio_paths = self.upload_to_minio(isa, train_test_df, gt_df)

            # Step 5: Cleanup executed notebooks
            logger.info("\n[5/5] Cleaning up executed notebooks...")
            self.cleanup_executed_notebooks()

            logger.info("\n" + "="*80)
            logger.info("✓ Pipeline completed successfully!")
            logger.info("="*80)
            logger.info("Data available in MinIO bucket 'raw':")
            logger.info(f"  - {minio_paths['train_test']}")
            logger.info(f"  - {minio_paths['ground_truth']}")
            logger.info("="*80)

            return True

        except Exception as e:
            logger.error(f"\n❌ Pipeline failed: {e}")
            import traceback
            traceback.print_exc()
            # Cleanup even on failure
            self.cleanup_executed_notebooks()
            return False
