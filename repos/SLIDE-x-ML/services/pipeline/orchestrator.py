"""Pipeline Orchestrator for SLIDE-x-ML.

Runs the complete ML pipeline from pre-existing CSV files:
1. Merge 4 CSV files per ISA
2. Split by FUNCTION column (ground truth vs train/test)
3. Upload to MinIO
4. Prepare training splits (train/val/test parquet)
5. Train models for all targets
6. Evaluate on ground truth
7. Generate CSV reports with timing
"""

import logging
import re
import time
import traceback
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Optional

import bentoml
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from config.settings import (
    ISAType,
    TargetType,
    get_settings,
    get_targets_for_isa,
)

logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    """Orchestrate the full ML pipeline from pre-existing CSV files."""

    # ISA prefix mapping for CSV file names
    ISA_FILE_PREFIX = {
        ISAType.ARM: "Arm",
        ISAType.ATMEGA: "Atmega328p",
        ISAType.LEON3: "Leon3",
        ISAType.RISCV: "RiscV",
        ISAType.THUMB: "Thumb",
        ISAType.ARTIX7: "xc7a100t-1csg324-Artix-7-200-MHz",
    }

    BENCHMARKS = [
        "KERNEL-DECIMAL",
        "KERNEL-INT",
        "RECIPE-DECIMAL",
        "RECIPE-INT",
    ]

    GROUND_TRUTH_FUNCTIONS = ["bfs", "cnt", "fac", "insertionsort"]

    CATEGORICAL_FEATURES = ["DEVICE", "BOARD", "FUNCTION", "DATA_TYPE", "OPT_FLAG"]

    # Regex pattern for characters that XGBoost/LightGBM don't support
    _SANITIZE_RE = re.compile(r"[\[\]<>{}\s]")

    def __init__(self):
        self.settings = get_settings()
        self.timing_records: list[dict] = []

    @staticmethod
    def _sanitize_feature_names(df: pd.DataFrame) -> pd.DataFrame:
        """Sanitize DataFrame column names for XGBoost/LightGBM compatibility.

        Replaces characters that cause errors: [ ] < > { } and whitespace.
        Deduplicates any resulting column name collisions by appending _2, _3, etc.
        """
        # Step 1: Replace special characters
        new_cols = [PipelineOrchestrator._SANITIZE_RE.sub("_", str(c)) for c in df.columns]

        # Step 2: Deduplicate
        seen: dict[str, int] = {}
        deduped = []
        for col in new_cols:
            if col in seen:
                seen[col] += 1
                deduped.append(f"{col}{seen[col]}")
            else:
                seen[col] = 1
                deduped.append(col)

        df = df.copy()
        df.columns = deduped
        return df

    def run(
        self,
        isa: ISAType,
        profile: str = "quick",
        target: Optional[TargetType] = None,
        dataset_dir: Optional[Path] = None,
        reports_dir: Optional[Path] = None,
        test_size: float = 0.20,
        val_size: float = 0.20,
    ) -> bool:
        """Execute the full pipeline. Returns True on success."""
        from services.ingestion import DataLoader

        targets = [target] if target else list(get_targets_for_isa(isa))

        if dataset_dir is None:
            dataset_dir = Path("/app/SLIDE-x-00-Ingestion/Collect_Raw_Data_AND_Clean/dataset")
        if reports_dir is None:
            reports_dir = Path("/app/reports")

        pipeline_start = time.time()

        print("=" * 80)
        print("SLIDE-x-ML Full Pipeline (from CSV)")
        print("=" * 80)
        print(f"  ISA:      {isa.value}")
        print(f"  Profile:  {profile}")
        print(f"  Targets:  {len(targets)} ({', '.join(t.value for t in targets)})")
        print(f"  Dataset:  {dataset_dir}")
        print(f"  Reports:  {reports_dir}")
        print("=" * 80)

        try:
            # Step 1: Merge & Split
            print(f"\n{'='*80}")
            print("[Step 1/6] Merging CSV files and splitting by FUNCTION...")
            print(f"{'='*80}")
            t0 = time.time()
            train_test_df, gt_df = self._step1_merge_and_split(isa, dataset_dir)
            self._record_timing("1", "Merge CSV & FUNCTION-based split", t0, time.time())

            # Step 2: Upload to MinIO
            print(f"\n{'='*80}")
            print("[Step 2/6] Uploading to MinIO...")
            print(f"{'='*80}")
            t0 = time.time()
            minio_paths = self._step2_upload_to_minio(isa, train_test_df, gt_df)
            self._record_timing("2", "Upload to MinIO", t0, time.time())

            # Step 3: Prepare Training
            print(f"\n{'='*80}")
            print("[Step 3/6] Preparing training splits (CSV -> Parquet)...")
            print(f"{'='*80}")
            t0 = time.time()
            version = self._step3_prepare_training(isa, test_size, val_size)
            self._record_timing("3", "Prepare training splits (train/val/test parquet)", t0, time.time())

            # Step 4: Train all targets
            print(f"\n{'='*80}")
            print(f"[Step 4/6] Training {len(targets)} target(s) with profile '{profile}'...")
            print(f"{'='*80}")
            t0 = time.time()
            training_outcomes = self._step4_train_all_targets(isa, targets, profile, version)
            self._record_timing("4", f"Train {len(targets)} targets (profile: {profile})", t0, time.time())

            # Step 5: Ground Truth Evaluation (ALL models)
            print(f"\n{'='*80}")
            print("[Step 5/6] Evaluating ALL models on ground truth...")
            print(f"{'='*80}")
            t0 = time.time()
            gt_results = self._step5_ground_truth_evaluation(isa, targets, training_outcomes)
            self._record_timing("5", "Ground truth evaluation (all models)", t0, time.time())

            # Step 6: Generate Reports
            print(f"\n{'='*80}")
            print("[Step 6/6] Generating CSV reports...")
            print(f"{'='*80}")
            t0 = time.time()
            self._step6_generate_reports(isa, targets, training_outcomes, gt_results, reports_dir)
            self._record_timing("6", "Generate CSV reports", t0, time.time())

            # Final summary
            total_time = time.time() - pipeline_start
            self._record_timing("total", "Total pipeline execution", pipeline_start, time.time())
            self._save_timing_csv(isa, reports_dir)

            print(f"\n{'='*80}")
            print("PIPELINE COMPLETED SUCCESSFULLY!")
            print(f"{'='*80}")
            print(f"  Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
            print(f"  Reports:    {reports_dir / isa.value}/")
            print(f"  MinIO:      {minio_paths.get('train_test', 'N/A')}")
            print(f"{'='*80}\n")

            return True

        except Exception as e:
            total_time = time.time() - pipeline_start
            logger.error(f"Pipeline failed after {total_time:.1f}s: {e}")
            traceback.print_exc()

            # Save timing even on failure
            self._record_timing("total", f"Pipeline FAILED after", pipeline_start, time.time())
            try:
                self._save_timing_csv(isa, reports_dir)
            except Exception:
                pass

            return False

    # =========================================================================
    # Step 1: Merge CSV files and split by FUNCTION
    # =========================================================================

    def _step1_merge_and_split(
        self, isa: ISAType, dataset_dir: Path
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Read 4 CSV files for ISA, merge, split by FUNCTION column."""
        csv_files = self._get_csv_files(isa, dataset_dir)

        # Read and concatenate (auto-detect delimiter: semicolon or comma)
        dfs = []
        for csv_path in csv_files:
            if not csv_path.exists():
                raise FileNotFoundError(f"CSV file not found: {csv_path}")
            # Auto-detect delimiter by checking first line
            with open(csv_path, "r") as f:
                header = f.readline()
            sep = ";" if ";" in header else ","
            df = pd.read_csv(csv_path, sep=sep)
            print(f"  Loaded {csv_path.name}: {len(df)} rows, {len(df.columns)} cols (sep='{sep}')")
            dfs.append(df)

        merged_df = pd.concat(dfs, ignore_index=True)
        print(f"\n  Merged total: {len(merged_df)} rows, {len(merged_df.columns)} cols")

        # Drop rows with missing FUNCTION (can happen from concat misalignment)
        merged_df = merged_df.dropna(subset=["FUNCTION"])
        print(f"  After dropping NaN FUNCTION: {len(merged_df)} rows")

        # Show unique FUNCTION values
        functions = sorted(merged_df["FUNCTION"].dropna().unique())
        print(f"  Unique FUNCTIONs: {len(functions)}")
        print(f"  Ground truth functions: {self.GROUND_TRUTH_FUNCTIONS}")

        # Split by FUNCTION
        gt_df = merged_df[merged_df["FUNCTION"].isin(self.GROUND_TRUTH_FUNCTIONS)].copy()
        train_test_df = merged_df[~merged_df["FUNCTION"].isin(self.GROUND_TRUTH_FUNCTIONS)].copy()

        print(f"\n  Train/Test: {len(train_test_df)} rows ({len(train_test_df['FUNCTION'].unique())} functions)")
        print(f"  Ground Truth: {len(gt_df)} rows ({len(gt_df['FUNCTION'].unique())} functions)")

        if len(gt_df) == 0:
            raise ValueError(
                f"No ground truth rows found! "
                f"FUNCTION column doesn't contain any of {self.GROUND_TRUTH_FUNCTIONS}"
            )

        print("  ✓ Step 1 complete")
        return train_test_df, gt_df

    def _get_csv_files(self, isa: ISAType, dataset_dir: Path) -> list[Path]:
        """Build file paths for the 4 CSV files for the ISA."""
        prefix = self.ISA_FILE_PREFIX[isa]
        return [
            dataset_dir / f"{prefix}-{benchmark}.csv"
            for benchmark in self.BENCHMARKS
        ]

    # =========================================================================
    # Step 2: Upload to MinIO
    # =========================================================================

    def _step2_upload_to_minio(
        self, isa: ISAType, train_test_df: pd.DataFrame, gt_df: pd.DataFrame
    ) -> dict[str, str]:
        """Upload train_test and ground_truth CSVs to MinIO."""
        from services.aggregation.notebook_aggregator import NotebookAggregator

        aggregator = NotebookAggregator()
        paths = aggregator.upload_to_minio(isa, train_test_df, gt_df)
        print("  ✓ Step 2 complete")
        return paths

    # =========================================================================
    # Step 3: Prepare Training (CSV -> Parquet splits)
    # =========================================================================

    def _step3_prepare_training(
        self, isa: ISAType, test_size: float = 0.20, val_size: float = 0.20
    ) -> str:
        """Load from MinIO, split into train/val/test parquet."""
        from services.ingestion import DataLoader

        loader = DataLoader()

        # Load all train_test CSVs from MinIO
        df_combined = loader.load_aggregated_train_test(isa)
        print(f"  Loaded from MinIO: {len(df_combined)} rows")

        # Split into train/val/test
        train_ratio = 1.0 - test_size - val_size

        df_trainval, df_test = train_test_split(
            df_combined, test_size=test_size, random_state=42, shuffle=True,
        )
        val_ratio_adjusted = val_size / (train_ratio + val_size)
        df_train, df_val = train_test_split(
            df_trainval, test_size=val_ratio_adjusted, random_state=42, shuffle=True,
        )

        print(f"  Train: {len(df_train)} rows ({len(df_train)/len(df_combined)*100:.1f}%)")
        print(f"  Val:   {len(df_val)} rows ({len(df_val)/len(df_combined)*100:.1f}%)")
        print(f"  Test:  {len(df_test)} rows ({len(df_test)/len(df_combined)*100:.1f}%)")

        # Save to MinIO as parquet
        version = loader.generate_version(prefix="pipeline_")

        splits = {"train": df_train, "val": df_val, "test": df_test}
        for split_name, split_df in splits.items():
            split_path = f"splits/{isa.value}/{version}/data_{split_name}.parquet"
            loader._upload_parquet(split_df, split_path)
            print(f"  ✓ {split_path}")

        print(f"  ✓ Step 3 complete (version: {version})")
        return version

    # =========================================================================
    # Step 4: Train all targets
    # =========================================================================

    def _step4_train_all_targets(
        self,
        isa: ISAType,
        targets: list[TargetType],
        profile: str,
        version: str,
    ) -> dict[str, tuple]:
        """Train models for all targets. Returns {target_value: (all_results, best_result)}."""
        from services.ingestion import DataLoader
        from services.training import AutoMLTrainer
        from services.validation import DataCleaner

        loader = DataLoader()
        trainer = AutoMLTrainer()
        cleaner = DataCleaner()

        # Load splits for THIS run's version explicitly. list_datasets()
        # returns every split version ever written for this ISA with no
        # recency ordering, so picking next(...) from it (the previous
        # approach) silently grabbed whichever version MinIO listed first
        # (lexicographically, i.e. the OLDEST) instead of the one just
        # written by _step3_prepare_training - variant/retraining runs were
        # training on stale data while reporting on their own fresh GT set.
        train_path = f"splits/{isa.value}/{version}/data_train.parquet"
        val_path = f"splits/{isa.value}/{version}/data_val.parquet"

        df_train = loader.load_parquet(train_path)
        try:
            df_val = loader.load_parquet(val_path)
        except Exception:
            df_val = None

        training_outcomes = {}

        for i, target_type in enumerate(targets, 1):
            target_start = time.time()
            print(f"\n  [{i}/{len(targets)}] Training target: {target_type.value}")
            print(f"  {'-'*60}")

            try:
                # Split features from target
                X_train, y_train = cleaner.split_features_target(df_train, target_type, isa)
                X_val, y_val = None, None
                if df_val is not None:
                    X_val, y_val = cleaner.split_features_target(df_val, target_type, isa)

                # Report NaN count (handled per-model in trainer via SimpleImputer)
                nan_count = int(X_train.isna().sum().sum())
                if nan_count > 0:
                    print(f"  NaN values: {nan_count} (imputed per-model via median)")

                # Sanitize feature names for XGBoost/LightGBM compatibility
                X_train = self._sanitize_feature_names(X_train)
                if X_val is not None:
                    X_val = self._sanitize_feature_names(X_val)

                print(f"  Features: {X_train.shape[1]}, Train samples: {len(X_train)}")

                # Train from config
                results = trainer.train_from_config(
                    X_train=X_train, y_train=y_train,
                    X_val=X_val, y_val=y_val,
                    isa=isa, target=target_type,
                    profile=profile,
                )

                if not results:
                    print(f"  ⚠ No results for {target_type.value}")
                    continue

                # Show results with per-model training time
                for r in results:
                    print(f"    {r.model_type:25} MAE={r.metrics['mae']:.4f}  R²={r.metrics['r2']:.4f}  [{r.training_time:.1f}s]")

                # Record per-model timing in pipeline_timing.csv
                cumulative = 0.0
                for r in results:
                    model_start = target_start + cumulative
                    model_end = model_start + r.training_time
                    self._record_timing(
                        f"4.{i}.{r.model_type}",
                        f"Train {target_type.value}/{r.model_type}",
                        model_start, model_end,
                    )
                    cumulative += r.training_time

                # Select best model (saves to BentoML)
                best = trainer.select_best_model(results)
                target_time = time.time() - target_start
                print(f"  ✓ Best: {best.model_type} (MAE={best.metrics['mae']:.4f}) [{target_time:.1f}s]")

                # Record per-target timing
                self._record_timing(
                    f"4.{i}", f"Train {target_type.value} ({len(results)} models)",
                    target_start, time.time(),
                )

                training_outcomes[target_type.value] = (results, best)

            except Exception as e:
                print(f"  ✗ Failed for {target_type.value}: {e}")
                logger.error(f"Training failed for {target_type.value}: {e}")
                traceback.print_exc()

        print(f"\n  ✓ Step 4 complete: {len(training_outcomes)}/{len(targets)} targets trained")
        return training_outcomes

    # =========================================================================
    # Step 5: Ground Truth Evaluation (ALL models) + Categorical Breakdowns
    # =========================================================================

    def _step5_ground_truth_evaluation(
        self,
        isa: ISAType,
        targets: list[TargetType],
        training_outcomes: dict,
    ) -> dict[str, dict]:
        """Evaluate ALL trained models per target on ground truth AND train_test data.

        Returns:
            {target_value: {
                "all_models": DataFrame with aggregate GT metrics per model,
                "best_predictions": DataFrame with per-sample predictions (best model),
                "breakdowns": {feature_name: DataFrame} per categorical feature,
            }}
        """
        from services.ingestion import DataLoader

        loader = DataLoader()

        # Load ground truth from MinIO
        objects = list(loader.minio.list_objects(
            bucket_name="raw", prefix=f"{isa.value}/", recursive=True,
        ))
        gt_files = [obj for obj in objects if "ground_truth" in obj.object_name and obj.object_name.endswith(".csv")]
        tt_files = [obj for obj in objects if "train_test" in obj.object_name and obj.object_name.endswith(".csv")]

        if not gt_files:
            print("  ⚠ No ground truth files found in MinIO")
            return {}

        # Load GT
        gt_file = sorted(gt_files, key=lambda x: x.last_modified, reverse=True)[0]
        print(f"  Using GT: {gt_file.object_name}")
        response = loader.minio.get_object(bucket_name="raw", object_name=gt_file.object_name)
        data = response.read()
        response.close()
        response.release_conn()
        gt_df = pd.read_csv(BytesIO(data))
        print(f"  GT samples: {len(gt_df)}")

        # Load train_test for categorical breakdowns
        tt_df = None
        if tt_files:
            tt_file = sorted(tt_files, key=lambda x: x.last_modified, reverse=True)[0]
            print(f"  Using train_test: {tt_file.object_name}")
            response = loader.minio.get_object(bucket_name="raw", object_name=tt_file.object_name)
            data = response.read()
            response.close()
            response.release_conn()
            tt_df = pd.read_csv(BytesIO(data))
            print(f"  Train/Test samples: {len(tt_df)}")

        # Sanitize column names to match training feature names
        gt_df = self._sanitize_feature_names(gt_df)
        if tt_df is not None:
            tt_df = self._sanitize_feature_names(tt_df)

        # Show categorical features info
        for cat in self.CATEGORICAL_FEATURES:
            gt_vals = sorted(gt_df[cat].dropna().unique()) if cat in gt_df.columns else []
            tt_vals = sorted(tt_df[cat].dropna().unique()) if tt_df is not None and cat in tt_df.columns else []
            print(f"  {cat}: GT={len(gt_vals)} values, Train/Test={len(tt_vals)} values")

        gt_results = {}

        # Use the same feature extraction as training (split_features_target)
        from services.validation import DataCleaner
        cleaner = DataCleaner()

        for target_type in targets:
            target_val = target_type.value
            if target_val not in training_outcomes:
                print(f"  ⚠ Skipping {target_val} (no trained model)")
                continue

            all_results, best = training_outcomes[target_val]

            # Validate target exists in GT
            if target_val not in gt_df.columns:
                print(f"  ⚠ Target '{target_val}' not in GT columns")
                continue

            # Filter GT to remove rows with NaN in target BEFORE split_features_target
            # This ensures gt_df aligns with X_gt and y_true_gt after the split
            gt_valid_mask = ~gt_df[target_val].isna()
            gt_df_filtered = gt_df[gt_valid_mask].copy()

            # Extract features using the SAME method as training (excludes metadata + targets)
            try:
                X_gt, y_true_gt_series = cleaner.split_features_target(gt_df_filtered, target_type, isa)
                y_true_gt = y_true_gt_series.values
            except Exception as e:
                print(f"  ⚠ Cannot extract features for {target_val}: {e}")
                continue

            # Also prepare train_test data
            y_true_tt = None
            X_tt = None
            tt_df_filtered = None
            if tt_df is not None and target_val in tt_df.columns:
                try:
                    # Filter train_test to remove NaN in target (aligns with X_tt/y_true_tt)
                    tt_valid_mask = ~tt_df[target_val].isna()
                    tt_df_filtered = tt_df[tt_valid_mask].copy()

                    X_tt, y_true_tt_series = cleaner.split_features_target(tt_df_filtered, target_type, isa)
                    y_true_tt = y_true_tt_series.values
                except Exception:
                    X_tt, y_true_tt, tt_df_filtered = None, None, None

            print(f"\n  Target: {target_val} ({len(all_results)} models to evaluate)")

            # Evaluate ALL models
            model_gt_records = []
            best_pred_df = None
            # Collect predictions for categorical breakdown
            model_predictions_gt = []   # [(model_type, y_true, y_pred, is_best)]
            model_predictions_tt = []

            for result in all_results:
                if result.model is None:
                    print(f"    ⚠ {result.model_type}: no fitted model in memory, skipping")
                    continue

                t_model_start = time.time()
                is_best = result.model_type == best.model_type

                try:
                    # --- Predict on GT ---
                    # Align columns to what THIS model was trained on: X_gt is
                    # re-derived independently (fresh MinIO reload) and can
                    # diverge in column count/order from X_train (e.g. the
                    # E3 engineered-features variant), which breaks predict()
                    # on column-count-sensitive estimators (sklearn/xgboost/
                    # lightgbm). Reindexing to the fitted feature_names makes
                    # prediction robust regardless of the upstream cause.
                    X_gt_pred = (X_gt.reindex(columns=result.feature_names, fill_value=0)
                                 if result.feature_names else X_gt)
                    y_pred_gt = result.model.predict(X_gt_pred.values)
                    t_model_end = time.time()
                    gt_eval_time = round(t_model_end - t_model_start, 4)

                    mae = mean_absolute_error(y_true_gt, y_pred_gt)
                    rmse = np.sqrt(mean_squared_error(y_true_gt, y_pred_gt))
                    r2 = r2_score(y_true_gt, y_pred_gt) if len(y_true_gt) > 1 else float("nan")
                    abs_errors = np.abs(y_true_gt - y_pred_gt)
                    pct_errors = np.abs((y_true_gt - y_pred_gt) / (y_true_gt + 1e-10)) * 100
                    mape = float(np.mean(pct_errors))
                    rel = 1.0 - (mae / (np.mean(np.abs(y_true_gt)) + 1e-10))

                    # Normalized RMSE metrics (4 variants)
                    y_range_gt = np.max(y_true_gt) - np.min(y_true_gt)
                    y_mean_gt = np.mean(y_true_gt)
                    gt_nrmse_range = float(rmse / y_range_gt) if y_range_gt > 0 else 0.0
                    gt_nrmse_mean = float(rmse / y_mean_gt) if y_mean_gt != 0 else 0.0
                    gt_nrmspe_range = float((rmse / y_range_gt) * 100) if y_range_gt > 0 else 0.0
                    gt_nrmspe_mean = float((rmse / y_mean_gt) * 100) if y_mean_gt != 0 else 0.0

                    marker = " ★" if is_best else ""
                    print(
                        f"    {result.model_type:25} "
                        f"MAE={mae:<12.2f} R²={r2:<8.4f} REL={rel:<8.4f} "
                        f"MAPE={mape:<8.2f}% [{gt_eval_time:.4f}s]{marker}"
                    )

                    model_gt_records.append({
                        "model": result.model_type,
                        "isa": isa.value,
                        "target": target_val,
                        "gt_mae": mae,
                        "gt_rmse": rmse,
                        "gt_r2": r2,
                        "gt_mape": mape,
                        "gt_nrmse_range": gt_nrmse_range,
                        "gt_nrmse_mean": gt_nrmse_mean,
                        "gt_nrmspe_range": gt_nrmspe_range,
                        "gt_nrmspe_mean": gt_nrmspe_mean,
                        "gt_rel": rel,
                        "train_mae": result.metrics["mae"],
                        "train_rmse": result.metrics["rmse"],
                        "train_r2": result.metrics["r2"],
                        "train_nrmse_range": result.metrics.get("nrmse_range"),
                        "train_nrmse_mean": result.metrics.get("nrmse_mean"),
                        "train_nrmspe_range": result.metrics.get("nrmspe_range"),
                        "train_nrmspe_mean": result.metrics.get("nrmspe_mean"),
                        "train_rel": result.metrics.get("rel"),
                        "train_mape": result.metrics["mape"],
                        "cv_mae_mean": result.cv_mean,
                        "cv_mae_std": result.cv_std,
                        "training_time": result.training_time,
                        "gt_eval_time": gt_eval_time,
                        "num_gt_samples": len(y_true_gt),
                        "is_best": is_best,
                    })

                    self._record_timing(
                        f"5.{target_val}.{result.model_type}",
                        f"GT eval {target_val}/{result.model_type}",
                        t_model_start, t_model_end,
                    )

                    model_predictions_gt.append((result.model_type, y_true_gt, y_pred_gt, is_best))

                    # Keep per-sample predictions for best model
                    if is_best:
                        best_pred_df = pd.DataFrame({
                            "sample_index": range(len(y_true_gt)),
                            "function": gt_df_filtered["FUNCTION"].values if "FUNCTION" in gt_df_filtered.columns else "unknown",
                            "actual": y_true_gt,
                            "predicted": y_pred_gt,
                            "absolute_error": abs_errors,
                            "percentage_error": pct_errors,
                            "model_type": result.model_type,
                            "mae": mae,
                            "rmse": rmse,
                            "r2": r2,
                            "mape": mape,
                            "nrmse_range": gt_nrmse_range,
                            "nrmse_mean": gt_nrmse_mean,
                            "nrmspe_range": gt_nrmspe_range,
                            "nrmspe_mean": gt_nrmspe_mean,
                            "rel": rel,
                        })

                    # --- Predict on train_test ---
                    if X_tt is not None:
                        X_tt_pred = (X_tt.reindex(columns=result.feature_names, fill_value=0)
                                     if result.feature_names else X_tt)
                        y_pred_tt = result.model.predict(X_tt_pred.values)
                        model_predictions_tt.append((result.model_type, y_true_tt, y_pred_tt, is_best))

                except Exception as e:
                    print(f"    ✗ {result.model_type}: {e}")
                    logger.error(f"GT eval failed for {target_val}/{result.model_type}: {e}")

            # Compute categorical breakdowns
            breakdowns = {}
            if model_predictions_gt:
                t_bd_start = time.time()
                gt_breakdowns = self._compute_categorical_breakdowns(
                    model_predictions_gt, gt_df_filtered, "ground_truth",
                )
                tt_breakdowns = {}
                if model_predictions_tt and tt_df_filtered is not None:
                    tt_breakdowns = self._compute_categorical_breakdowns(
                        model_predictions_tt, tt_df_filtered, "train_test",
                    )

                # Merge GT + train_test breakdowns per feature
                for feat in self.CATEGORICAL_FEATURES:
                    dfs = []
                    if feat in gt_breakdowns:
                        dfs.append(gt_breakdowns[feat])
                    if feat in tt_breakdowns:
                        dfs.append(tt_breakdowns[feat])
                    if dfs:
                        breakdowns[feat] = pd.concat(dfs, ignore_index=True)

                t_bd_end = time.time()
                n_cats = sum(len(v) for v in breakdowns.values())
                print(f"    Categorical breakdowns: {len(breakdowns)} features, {n_cats} rows [{t_bd_end - t_bd_start:.2f}s]")
                self._record_timing(
                    f"5.{target_val}.breakdowns",
                    f"Categorical breakdowns {target_val}",
                    t_bd_start, t_bd_end,
                )

            if model_gt_records:
                gt_results[target_val] = {
                    "all_models": pd.DataFrame(model_gt_records),
                    "best_predictions": best_pred_df,
                    "breakdowns": breakdowns,
                }

        print(f"\n  ✓ Step 5 complete: {len(gt_results)}/{len(targets)} targets evaluated on GT")
        return gt_results

    # =========================================================================
    # Categorical Breakdown Helper
    # =========================================================================

    def _compute_categorical_breakdowns(
        self,
        model_predictions: list[tuple],
        data_df: pd.DataFrame,
        dataset_name: str,
    ) -> dict[str, pd.DataFrame]:
        """Compute per-category metrics for each model on a dataset.

        Args:
            model_predictions: List of (model_type, y_true, y_pred, is_best)
            data_df: DataFrame with categorical columns (same rows as y_true/y_pred)
            dataset_name: "ground_truth" or "train_test"

        Returns:
            {feature_name: DataFrame with per-category metrics}
        """
        breakdowns = {}

        for cat_feature in self.CATEGORICAL_FEATURES:
            if cat_feature not in data_df.columns:
                continue

            records = []
            unique_values = sorted(data_df[cat_feature].dropna().unique(), key=str)

            for model_type, y_true, y_pred, is_best in model_predictions:
                # Global metrics (ALL)
                records.append(self._compute_subset_metrics(
                    model_type, y_true, y_pred, is_best,
                    cat_feature, "ALL", dataset_name, len(y_true),
                ))

                # Per-category metrics
                for val in unique_values:
                    mask = (data_df[cat_feature] == val).values
                    n = mask.sum()
                    if n < 2:
                        continue
                    records.append(self._compute_subset_metrics(
                        model_type, y_true[mask], y_pred[mask], is_best,
                        cat_feature, str(val), dataset_name, n,
                    ))

            breakdowns[cat_feature] = pd.DataFrame(records)

        return breakdowns

    @staticmethod
    def _compute_subset_metrics(
        model_type: str, y_true, y_pred, is_best: bool,
        cat_feature: str, cat_value: str, dataset: str, n: int,
    ) -> dict:
        """Compute metrics for a subset of data (categorical breakdown)."""
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else float("nan")
        pct_errors = np.abs((y_true - y_pred) / (y_true + 1e-10)) * 100
        mape = float(np.mean(pct_errors))
        rel = 1.0 - (mae / (np.mean(np.abs(y_true)) + 1e-10))

        # Normalized RMSE metrics (4 variants)
        y_range = np.max(y_true) - np.min(y_true)
        y_mean = np.mean(y_true)
        nrmse_range = float(rmse / y_range) if y_range > 0 else 0.0
        nrmse_mean = float(rmse / y_mean) if y_mean != 0 else 0.0
        nrmspe_range = float((rmse / y_range) * 100) if y_range > 0 else 0.0
        nrmspe_mean = float((rmse / y_mean) * 100) if y_mean != 0 else 0.0

        return {
            "model": model_type,
            cat_feature: cat_value,
            "dataset": dataset,
            "num_samples": n,
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 6),
            "mape": round(mape, 4),
            "nrmse_range": round(nrmse_range, 6),
            "nrmse_mean": round(nrmse_mean, 6),
            "nrmspe_range": round(nrmspe_range, 4),
            "nrmspe_mean": round(nrmspe_mean, 4),
            "rel": round(rel, 6),
            "is_best": is_best,
        }

    # =========================================================================
    # Step 6: Generate Reports
    # =========================================================================

    def _step6_generate_reports(
        self,
        isa: ISAType,
        targets: list[TargetType],
        training_outcomes: dict,
        gt_results: dict,
        reports_dir: Path,
    ) -> None:
        """Generate all CSV reports."""
        from services.training import AutoMLTrainer

        trainer = AutoMLTrainer()
        report_dir = reports_dir / isa.value
        report_dir.mkdir(parents=True, exist_ok=True)

        # 1. Training Results CSV (per target)
        for target_type in targets:
            target_val = target_type.value
            if target_val not in training_outcomes:
                continue

            all_results, best = training_outcomes[target_val]
            df = trainer.compare_models(all_results)
            df["is_best"] = df["model"] == best.model_type
            path = report_dir / f"{isa.value}_{target_val}_training_results.csv"
            df.to_csv(path, index=False)
            print(f"  ✓ {path.name}")

        # 2. Ground Truth ALL MODELS CSV (per target) — NEW
        for target_val, gt_data in gt_results.items():
            all_models_df = gt_data.get("all_models")
            if all_models_df is not None and not all_models_df.empty:
                path = report_dir / f"{isa.value}_{target_val}_groundtruth_all_models.csv"
                all_models_df.to_csv(path, index=False)
                print(f"  ✓ {path.name}")

        # 3. Ground Truth Predictions CSV - best model per-sample (per target)
        for target_val, gt_data in gt_results.items():
            pred_df = gt_data.get("best_predictions")
            if pred_df is not None and not pred_df.empty:
                path = report_dir / f"{isa.value}_{target_val}_groundtruth_predictions.csv"
                pred_df.to_csv(path, index=False)
                print(f"  ✓ {path.name}")

        # 3b. Categorical Breakdown CSVs (per target, per feature)
        for target_val, gt_data in gt_results.items():
            breakdowns = gt_data.get("breakdowns", {})
            for cat_feature, bd_df in breakdowns.items():
                if bd_df is not None and not bd_df.empty:
                    path = report_dir / f"{isa.value}_{target_val}_breakdown_{cat_feature}.csv"
                    bd_df.to_csv(path, index=False)
                    print(f"  ✓ {path.name}")

        # 4. Best Models Summary CSV
        best_records = []
        for target_type in targets:
            target_val = target_type.value
            if target_val not in training_outcomes:
                continue

            all_results, best = training_outcomes[target_val]

            # Include GT metrics if available
            gt_metrics = {}
            if target_val in gt_results:
                gt_all = gt_results[target_val].get("all_models")
                if gt_all is not None:
                    best_gt_row = gt_all[gt_all["is_best"] == True]
                    if not best_gt_row.empty:
                        row = best_gt_row.iloc[0]
                        gt_metrics = {
                            "gt_mae": row["gt_mae"],
                            "gt_rmse": row["gt_rmse"],
                            "gt_r2": row["gt_r2"],
                            "gt_mape": row["gt_mape"],
                            "gt_nrmse_range": row.get("gt_nrmse_range"),
                            "gt_nrmse_mean": row.get("gt_nrmse_mean"),
                            "gt_nrmspe_range": row.get("gt_nrmspe_range"),
                            "gt_nrmspe_mean": row.get("gt_nrmspe_mean"),
                            "gt_rel": row["gt_rel"],
                        }

            best_records.append({
                "isa": isa.value,
                "target": target_val,
                "best_model": best.model_type,
                "mae": best.metrics["mae"],
                "rmse": best.metrics["rmse"],
                "r2": best.metrics["r2"],
                "r2_pvalue": best.metrics.get("r2_pvalue"),
                "rel": best.metrics.get("rel"),
                "mape": best.metrics["mape"],
                "nrmse_range": best.metrics.get("nrmse_range"),
                "nrmse_mean": best.metrics.get("nrmse_mean"),
                "nrmspe_range": best.metrics.get("nrmspe_range"),
                "nrmspe_mean": best.metrics.get("nrmspe_mean"),
                "correlation": best.metrics.get("correlation"),
                "cv_mae_mean": best.cv_mean,
                "cv_mae_std": best.cv_std,
                "training_time": best.training_time,
                "num_models_evaluated": len(all_results),
                **gt_metrics,
            })

        if best_records:
            path = report_dir / f"{isa.value}_best_models_summary.csv"
            pd.DataFrame(best_records).to_csv(path, index=False)
            print(f"  ✓ {path.name}")

        print(f"\n  ✓ Step 6 complete: reports saved to {report_dir}")

    # =========================================================================
    # Timing utilities
    # =========================================================================

    def _record_timing(
        self, step: str, description: str, start_time: float, end_time: float
    ) -> None:
        """Record timing for a pipeline step."""
        self.timing_records.append({
            "step": step,
            "description": description,
            "start_time": datetime.fromtimestamp(start_time).isoformat(),
            "end_time": datetime.fromtimestamp(end_time).isoformat(),
            "duration_seconds": round(end_time - start_time, 2),
        })

    def _save_timing_csv(self, isa: ISAType, reports_dir: Path) -> None:
        """Save timing report CSV."""
        report_dir = reports_dir / isa.value
        report_dir.mkdir(parents=True, exist_ok=True)
        path = report_dir / f"{isa.value}_pipeline_timing.csv"
        pd.DataFrame(self.timing_records).to_csv(path, index=False)
        print(f"  ✓ {path.name}")
