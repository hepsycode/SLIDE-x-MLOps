# `reports/` — Exported experiment artifacts (paper source)

CSV/HTML/JSON artifacts produced by the paper experiments. These are the inputs the paper's
LaTeX tables and figures are extracted from (see the *Reproducing paper tables and figures*
section of the [root README](../../../README.md)). They are bind-mounted from the
`slidex-ml` container to this host folder.

> **Committed to this repository.** These artifacts (~1.5 GB, all individual files under
> GitHub's 100 MB limit) are version-controlled here, so the paper's exported results are
> available directly. Only the transient run logs (`_experiment_status.txt`,
> `_chain_runner.log`) are git-ignored (see [`../../../.gitignore`](../../../.gitignore)).
> The whole tree can also be regenerated with the [`../scripts_paper/`](../scripts_paper/)
> drivers.

## Run directories

| Directory pattern | Experiment | Content |
|-------------------|-----------|---------|
| `<isa>/` | **E1** (accuracy on held-out functions) | per-target reports (see below). |
| `<isa>-random/` | **E2** (random-split leakage stress test) | same structure as E1. |
| `<isa>-engineered/` | **E3** (engineered-feature provenance audit — leakage diagnostic, excluded from the main scorecard). | same structure as E1. |
| `<isa>-preshift/`, `<isa>-postshift/` | **E6** pre/post-retraining runs (aligned evaluation rows). | same structure as E1. |
| `<isa>-drift/` | **E6** Evidently drift report | `<isa>_drift_report.json`, `<isa>_drift_report.html`. |

`<isa>` ∈ {`arm`, `thumb`, `atmega`, `leon3`, `riscv`, `artix7`}.

## Per-target files (inside each run directory)

| File | Content |
|------|---------|
| `<isa>_<target>_training_results.csv` | Every trained model with train/val metrics + `is_best`. |
| `<isa>_<target>_groundtruth_all_models.csv` | All models re-evaluated on the held-out GT set (train vs GT metrics + timing). |
| `<isa>_<target>_groundtruth_predictions.csv` | Per-sample actual vs predicted (best model) — source of the E4 ranking metrics. |
| `<isa>_<target>_breakdown_{FUNCTION,BOARD,DATA_TYPE,OPT_FLAG,DEVICE}.csv` | Per-category metrics. |
| `<isa>_best_models_summary.csv` | Best model per target with train + GT metrics. |
| `<isa>_pipeline_timing.csv` | Per-step durations — source of the E5 speedup analysis. |
| `train_stats.csv` | Train-set mean/median per (ISA, target) for constant baselines. |

## Notes

- **Regenerated** by the drivers in [`../scripts_paper/`](../scripts_paper/); see the root
  README for commands. Re-running an ISA overwrites its run directories.
- Transient run logs (`_experiment_status.txt`, `_chain_runner.log`) are produced here too
  and are covered by the same ignore rule.
