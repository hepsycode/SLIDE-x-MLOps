# `scripts_paper/` — Paper experiment drivers (E1–E6)

Drivers that run the paper's evaluation experiments and write their outputs to
[`../reports/`](../reports/). They run **inside the `slidex-ml` container** (repo mounted at
`/app`) and must be executed **strictly sequentially** — all pipeline runs share MinIO
"most-recent-file" state, so concurrent runs corrupt each other (and cause a LightGBM
livelock on the reference machine).

## Experiment drivers

| Script | Experiment | Output run dir(s) |
|--------|-----------|-------------------|
| (CLI) `slidex-ml full-pipeline <isa> --profile all` | **E1** accuracy on held-out functions | `reports/<isa>/` |
| `run_random_split.py <isa> --profile all` | **E2** random-split leakage stress test | `reports/<isa>-random/` |
| `run_feature_ablation.py <isa> --profile all` | **E3** engineered-feature provenance audit (leakage diagnostic; excluded from the main scorecard) | `reports/<isa>-engineered/` |
| `run_shift_experiment.py <isa> --profile all` | **E6** drift + retraining under a controlled workload shift | `reports/<isa>-preshift/`, `-postshift/`, `-drift/` |
| `export_train_stats.py <isa>` | Train-set mean/median (constant baselines) → `reports/train_stats.csv` | — |
| `measure_timing.py <isa> --config <cfg>` | Optional measured fast/slow-path timing for E5 | `reports/<isa>-timing/` |

E4 (ranking) and E5 (speedup) are computed downstream from the E1 outputs and the SLIDE-x
timing CSVs; they require no additional training.

## Shared implementation

- `variants.py` — `PipelineOrchestrator` subclasses that change **only** the Step-1
  data-splitting/feature policy (`RandomSplitOrchestrator`, `EngineeredFeaturesOrchestrator`,
  `ShiftOrchestrator`) so every other stage matches the production code path, plus
  `run_and_relocate()` which moves a variant run into `reports/<name>/`.

## Orchestration wrappers (resumable, sequential)

These bash wrappers run the whole campaign in the correct order and log progress to
`reports/_experiment_status.txt` (transient, git-ignored):

- `rerun_e2e3e6_all_isas.sh` — full E2/E3/E6 for all six ISAs, then a note on extraction.
- `resume_experiments.sh` / `part2b_remaining_isas.sh` / `chain_runner.sh` /
  `part2_variants.sh` — resume/continue helpers used to survive interruptions (PC restarts).

## Usage

```bash
docker-compose run --rm --no-deps slidex-ml \
    python /app/scripts_paper/run_shift_experiment.py arm --profile all
```

See the [root README](../../../README.md) for the complete workflow and the paper
table/figure mapping.
