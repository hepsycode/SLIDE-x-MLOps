"""E6 (Eval-RQ3): distribution shift + retraining experiment ('new workload').

Runs the complete protocol and produces every artifact 06_rq3_drift.py needs:

1. Picks the shift functions S (new workload), disjoint from the standard
   GT functions. Their configurations are split once (seed 42) into
   S_train / S_eval; the GT rows (S_eval) are IDENTICAL in both runs.
2. PRE run  -> reports/<isa>-preshift : trained without any S data,
   evaluated on S_eval (degradation under shift).
3. POST run -> reports/<isa>-postshift: retrained including S_train,
   evaluated on the same S_eval (recovery after retraining).
4. Evidently drift report (reference = training features of the PRE run,
   current = shift-workload features) -> reports/<isa>-drift/.

Then extract with:
    python 06_rq3_drift.py --pre-run <isa>-preshift --post-run <isa>-postshift \
        --drift-json <reports>/<isa>-drift/<isa>_drift_report.json

Usage (inside the slidex-ml container):
    python /app/scripts_paper/run_shift_experiment.py arm --profile all
    python /app/scripts_paper/run_shift_experiment.py arm \
        --shift-functions fir,fft,matmul,qsort
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/app")

from config.settings import ISAType, TargetType, get_all_target_columns, get_settings  # noqa: E402
from variants import ShiftOrchestrator, run_and_relocate, config_key_cols  # noqa: E402

STANDARD_GT = ["bfs", "cnt", "fac", "insertionsort"]
REPORTS_ROOT = Path("/app/reports")


def load_merged(isa: ISAType, dataset_dir: Path) -> pd.DataFrame:
    orch = ShiftOrchestrator()  # reuse file discovery only
    frames = []
    for csv_path in orch._get_csv_files(isa, dataset_dir):
        with open(csv_path) as f:
            sep = ";" if ";" in f.readline() else ","
        frames.append(pd.read_csv(csv_path, sep=sep))
    df = pd.concat(frames, ignore_index=True)
    return df.dropna(subset=["FUNCTION"])


def default_shift_functions(df: pd.DataFrame, n: int = 4) -> list[str]:
    """Deterministic default: the n alphabetically-last functions that are
    not part of the standard GT set."""
    candidates = sorted(set(df["FUNCTION"].unique()) - set(STANDARD_GT))
    return candidates[-n:]


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric feature columns only (same exclusion as training)."""
    settings = get_settings()
    exclude = set(settings.data_contract.metadata_columns) | set(get_all_target_columns())
    cols = [c for c in df.columns
            if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    return df[cols]


def common_valid_columns(ref: pd.DataFrame, cur: pd.DataFrame) -> list[str]:
    """Columns usable for drift: present in both frames and not entirely
    NaN in either (Evidently >=0.7 rejects empty columns)."""
    cols = []
    for c in ref.columns:
        if c in cur.columns and ref[c].notna().any() and cur[c].notna().any():
            cols.append(c)
    return cols


def drift_report(isa: ISAType, reference: pd.DataFrame, current: pd.DataFrame) -> None:
    out_dir = REPORTS_ROOT / f"{isa.value}-drift"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{isa.value}_drift_report.json"
    html_path = out_dir / f"{isa.value}_drift_report.html"

    ref, cur = feature_frame(reference), feature_frame(current)
    keep = common_valid_columns(ref, cur)
    dropped = sorted(set(ref.columns) - set(keep))
    if dropped:
        print(f"  [drift] dropping empty/unusable columns: {dropped}")
    ref, cur = ref[keep], cur[keep]
    try:
        # evidently >= 0.5 (new API): Report.run returns a snapshot.
        from evidently import Report
        from evidently.presets import DataDriftPreset
        snapshot = Report([DataDriftPreset()]).run(reference_data=ref,
                                                   current_data=cur)
        snapshot.save_json(str(json_path))
        snapshot.save_html(str(html_path))
    except ImportError:
        # evidently 0.4.x (old API).
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref, current_data=cur)
        report.save_json(str(json_path))
        report.save_html(str(html_path))
    print(f"Drift report saved: {json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa")
    parser.add_argument("--profile", default="all")
    parser.add_argument("--target", default=None,
                        help="single target (default: all targets for ISA)")
    parser.add_argument("--shift-functions", default=None,
                        help="comma-separated FUNCTION names (default: auto)")
    parser.add_argument("--eval-fraction", type=float, default=0.5)
    parser.add_argument("--dataset-dir", type=Path,
                        default=Path("/app/SLIDE-x-00-Ingestion/Collect_Raw_Data_AND_Clean/dataset"))
    args = parser.parse_args()

    isa = ISAType(args.isa)
    merged = load_merged(isa, args.dataset_dir)

    shift = (args.shift_functions.split(",") if args.shift_functions
             else default_shift_functions(merged))
    missing = set(shift) - set(merged["FUNCTION"].unique())
    if missing:
        sys.exit(f"shift functions not in dataset: {sorted(missing)}")
    print(f"Shift functions (new workload): {shift}")
    target = TargetType(args.target) if args.target else None

    # Drift report: reference = everything except S, current = S rows.
    s_mask = merged["FUNCTION"].isin(shift)
    drift_report(isa, merged[~s_mask], merged[s_mask])

    # PRE run: new workload completely unseen.
    pre = ShiftOrchestrator()
    pre.shift_functions = shift
    pre.include_shift_train = False
    pre.eval_fraction = args.eval_fraction
    if not run_and_relocate(pre, isa, args.profile, f"{isa.value}-preshift",
                            target=target):
        sys.exit("pre-shift run failed")

    # POST run: retrained including S_train, same S_eval GT rows.
    post = ShiftOrchestrator()
    post.shift_functions = shift
    post.include_shift_train = True
    post.eval_fraction = args.eval_fraction
    if not run_and_relocate(post, isa, args.profile, f"{isa.value}-postshift",
                            target=target):
        sys.exit("post-shift run failed")

    print("\nShift experiment complete. Extract with:")
    print(f"  python 06_rq3_drift.py --pre-run {isa.value}-preshift "
          f"--post-run {isa.value}-postshift "
          f"--drift-json <reports>/{isa.value}-drift/{isa.value}_drift_report.json")


if __name__ == "__main__":
    main()
