"""Export train-set mean/median per (isa, target) for the constant baselines.

The paper's Mean/Median baselines predict the TRAINING-set mean/median of
each target; the paired Wilcoxon tests in 07_stat_tests.py need these
constants. This script loads the most recent train split parquet from MinIO
(the one produced by the last full-pipeline run for the ISA) and appends the
statistics to /app/reports/train_stats.csv.

Run it right after each ISA's full-pipeline run, e.g.:
    slidex-ml full-pipeline arm --profile all
    python /app/scripts_paper/export_train_stats.py arm
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/app")

from config.settings import ISAType, get_targets_for_isa  # noqa: E402

OUT_PATH = Path("/app/reports/train_stats.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa")
    args = parser.parse_args()
    isa = ISAType(args.isa)

    from services.ingestion import DataLoader
    loader = DataLoader()

    datasets = loader.list_datasets(isa=isa, stage="splits")
    train_sets = [d for d in datasets if d["object_path"].endswith("_train.parquet")]
    if not train_sets:
        sys.exit(f"no train parquet found in splits/ for {isa.value}; "
                 f"run the full pipeline first")
    # Versions embed a timestamp -> lexicographic max is the most recent.
    latest = max(train_sets, key=lambda d: d["object_path"])
    print(f"Using train split: {latest['object_path']}")
    df = loader.load_parquet(latest["object_path"])

    rows = []
    for target in get_targets_for_isa(isa):
        col = target.value
        if col not in df.columns:
            print(f"  [skip] target column '{col}' not in train split")
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        rows.append({
            "isa": isa.value, "target": col,
            "train_mean": float(series.mean()),
            "train_median": float(series.median()),
            "n_train": int(series.size),
            "source": latest["object_path"],
        })

    new = pd.DataFrame(rows)
    if OUT_PATH.is_file():
        old = pd.read_csv(OUT_PATH)
        old = old[old["isa"] != isa.value]  # replace this ISA's rows
        new = pd.concat([old, new], ignore_index=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH} ({len(new)} rows total)")


if __name__ == "__main__":
    main()
