"""E5 (Eval-RQ2): measure slow-path vs fast-path wall-clock per candidate.

Uses the framework's own BatchInferenceService, which drives SLIDE-x
launch.sh, executing the SAME candidate set twice:
- fast path : SimExe=0 (feature extraction + model inference, no ISS/HLS)
- slow path : SimExe=1 (full toolchain execution)

The measured seconds/candidate are written to
/app/reports/<isa>-timing/<isa>_timing_measurement.csv, which the paper's
05_rq2_speedup.py picks up automatically to compute S(K) and K*.

A batch-inference config JSON is required (same format as
`slidex-ml batch-inference`); it defines the benchmark subset used for the
measurement. Example:
{
  "benchmarkFolder": "/SLIDE-x/SLIDE-x-BENCH/CHStone",
  "optFlagsArr": ["-O2"], "optNameFolderArr": ["O2"],
  "filess": ["..."], "functions": ["..."], "indexes": [0],
  "simulations": 10, "targets": ["clockCycles"], "isa": "arm",
  "InputGen": 1, "GCovExe": 1, "FramaCExe": 1, "SimExe": 0
}

Usage (inside the slidex-ml container):
    python /app/scripts_paper/measure_timing.py arm --config /app/scripts_paper/timing_config_arm.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/app")


def run_once(config_dict: dict, sim_exe: int, slidex_root: Path,
             output_dir: Path) -> float:
    from services.inference.batch_inference import (
        BatchInferenceService, SLIDEXInferenceConfig)

    cfg = dict(config_dict)
    cfg["SimExe"] = sim_exe
    config = SLIDEXInferenceConfig.from_dict(cfg)
    service = BatchInferenceService()

    t0 = time.time()
    result = service.run_batch_inference(
        config=config, slidex_root=slidex_root, output_dir=output_dir)
    elapsed = time.time() - t0
    if result.get("status") != "success":
        raise RuntimeError(f"batch inference failed: {result.get('error')}")
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa")
    parser.add_argument("--config", type=Path, required=True,
                        help="batch-inference config JSON (benchmark subset)")
    parser.add_argument("--slidex-root", type=Path, default=Path("/SLIDE-x"))
    parser.add_argument("--repeats", type=int, default=1,
                        help="repetitions per mode (report the mean)")
    args = parser.parse_args()

    config_dict = json.loads(args.config.read_text())
    n_candidates = (len(config_dict.get("functions", []))
                    * max(1, len(config_dict.get("optFlagsArr", ["-O2"])))
                    * max(1, int(config_dict.get("simulations", 1))))
    if n_candidates == 0:
        sys.exit("config defines no candidates (functions empty)")
    print(f"Measuring {n_candidates} candidates per mode, "
          f"{args.repeats} repeat(s) each")

    out_dir = Path(f"/app/reports/{args.isa}-timing")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for mode, sim_exe in (("fast", 0), ("slow", 1)):
        durations = []
        for rep in range(args.repeats):
            print(f"\n--- {mode} path (SimExe={sim_exe}), repeat {rep + 1} ---")
            dt = run_once(config_dict, sim_exe, args.slidex_root,
                          out_dir / f"{mode}_rep{rep}")
            durations.append(dt)
            print(f"    wall-clock: {dt:.2f}s "
                  f"({dt / n_candidates:.4f}s/candidate)")
        mean_s = sum(durations) / len(durations)
        rows.append({
            "isa": args.isa, "mode": mode, "sim_exe": sim_exe,
            "n_candidates": n_candidates, "repeats": args.repeats,
            "total_seconds_mean": mean_s,
            "seconds_per_candidate": mean_s / n_candidates,
            "all_repeats_seconds": ";".join(f"{d:.2f}" for d in durations),
            "config": args.config.name,
        })

    out = out_dir / f"{args.isa}_timing_measurement.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
