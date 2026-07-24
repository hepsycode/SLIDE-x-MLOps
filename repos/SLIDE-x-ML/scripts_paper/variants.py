"""Pipeline variants for the paper's experiments E2/E3/E6.

These subclasses of PipelineOrchestrator change ONLY the dataset-splitting
(or feature-augmentation) policy of Step 1; every other pipeline step
(MinIO upload, train/val/test split, training, GT evaluation, reporting)
is exactly the production code path, so results stay comparable.

Run inside the slidex-ml container (repo mounted at /app).

IMPORTANT: pipeline runs share MinIO state via "most recent file" selection,
so variant runs must be executed sequentially, never in parallel.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from config.settings import ISAType
from services.pipeline.orchestrator import PipelineOrchestrator

RANDOM_SEED = 42

# Columns identifying one design configuration (subset used if present).
CONFIG_KEY_COLUMNS = ["FUNCTION", "DATA_TYPE", "OPT_FLAG", "MV_SIZE"]


def config_key_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in CONFIG_KEY_COLUMNS if c in df.columns]


class RandomSplitOrchestrator(PipelineOrchestrator):
    """E2 (leakage check): ground truth chosen as a RANDOM sample of design
    configurations instead of held-out functions. The same functions can
    therefore appear in both training and GT - which is precisely the
    leakage the paper's FUNCTION-aware protocol prevents."""

    gt_fraction: float = 0.15

    def _step1_merge_and_split(self, isa: ISAType, dataset_dir: Path):
        train_test_df, gt_df = super()._step1_merge_and_split(isa, dataset_dir)
        merged = pd.concat([train_test_df, gt_df], ignore_index=True)

        keys = config_key_cols(merged)
        configs = merged[keys].drop_duplicates()
        gt_configs = configs.sample(frac=self.gt_fraction, random_state=RANDOM_SEED)

        marker = merged[keys].merge(gt_configs.assign(_gt=1), on=keys, how="left")
        is_gt = marker["_gt"].fillna(0).astype(bool).to_numpy()

        gt_out = merged[is_gt].copy()
        tt_out = merged[~is_gt].copy()
        print(f"  [variant:random-split] GT = {len(gt_out)} rows "
              f"({len(gt_configs)} random configs, fraction={self.gt_fraction}); "
              f"train/test = {len(tt_out)} rows")
        return tt_out, gt_out


class EngineeredFeaturesOrchestrator(PipelineOrchestrator):
    """E3 (feature ablation): identical FUNCTION-aware split, but the merged
    dataset is augmented with the engineered features (Halstead-derived,
    complexity ratios, operator/control-flow/type features) BEFORE training.
    Comparing this run against the default run isolates the contribution of
    the engineered feature set (static-only vs static+engineered)."""

    def _step1_merge_and_split(self, isa: ISAType, dataset_dir: Path):
        from services.feature_engineering import FeatureEngineer

        train_test_df, gt_df = super()._step1_merge_and_split(isa, dataset_dir)
        engineer = FeatureEngineer()
        n_before = train_test_df.shape[1]
        train_test_df = engineer.compute_all_features(train_test_df, isa=isa)
        gt_df = engineer.compute_all_features(gt_df, isa=isa)
        print(f"  [variant:engineered] features: {n_before} -> "
              f"{train_test_df.shape[1]} columns")
        return train_test_df, gt_df


class ShiftOrchestrator(PipelineOrchestrator):
    """E6 (lifecycle under change): 'new workload' scenario.

    A set of shift functions S (disjoint from the standard GT functions)
    plays the role of the newly introduced workload. Their configurations
    are split once, deterministically, into S_train / S_eval:

    - pre-retraining run  (include_shift_train=False):
        training = all functions except S; GT = S_eval rows only.
        -> degradation of a model that never saw the new workload.
    - post-retraining run (include_shift_train=True):
        training = all except S_eval (S_train now included); GT = S_eval.
        -> recovery after retraining with data from the new workload.

    The GT rows are IDENTICAL in both runs, so per-sample paired tests
    (06_rq3_drift.py) remain valid.
    """

    shift_functions: list[str] = []
    include_shift_train: bool = False
    eval_fraction: float = 0.5

    def _step1_merge_and_split(self, isa: ISAType, dataset_dir: Path):
        train_test_df, gt_df = super()._step1_merge_and_split(isa, dataset_dir)
        merged = pd.concat([train_test_df, gt_df], ignore_index=True)

        if not self.shift_functions:
            raise ValueError("shift_functions must be set")

        s_mask = merged["FUNCTION"].isin(self.shift_functions)
        s_df = merged[s_mask]
        rest = merged[~s_mask]

        keys = config_key_cols(s_df)
        s_configs = s_df[keys].drop_duplicates()
        s_eval_configs = s_configs.sample(frac=self.eval_fraction,
                                          random_state=RANDOM_SEED)
        marker = s_df[keys].merge(s_eval_configs.assign(_eval=1), on=keys, how="left")
        is_eval = marker["_eval"].fillna(0).astype(bool).to_numpy()

        gt_out = s_df[is_eval].copy()
        if self.include_shift_train:
            tt_out = pd.concat([rest, s_df[~is_eval]], ignore_index=True)
        else:
            tt_out = rest.copy()

        mode = "post (retrained with new workload)" if self.include_shift_train \
            else "pre (new workload unseen)"
        print(f"  [variant:shift/{mode}] shift functions={self.shift_functions}; "
              f"GT={len(gt_out)} rows; train/test={len(tt_out)} rows")
        return tt_out, gt_out


def run_and_relocate(orchestrator: PipelineOrchestrator, isa: ISAType,
                     profile: str, out_name: str,
                     reports_root: Path = Path("/app/reports"),
                     target=None) -> bool:
    """Run a variant pipeline into a temp reports dir, then move the result
    to reports_root/<out_name> so the extraction scripts discover it as an
    independent run (same convention as reports/arm, reports/arm-OLD)."""
    tmp = Path("/tmp/variant_reports")
    if tmp.exists():
        shutil.rmtree(tmp)
    ok = orchestrator.run(isa=isa, profile=profile, reports_dir=tmp, target=target)
    src = tmp / isa.value
    dst = reports_root / out_name
    if src.exists():
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        print(f"Reports moved to {dst}")
    return ok
