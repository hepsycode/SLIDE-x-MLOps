# SLIDE-x-MLOps — Replication Package

This repository is the **replication package** for the paper:

> **Towards Data and Machine Learning Operations for Hardware/Software Co-Design of Embedded Systems**
> Vittoriano Muttillo, Vincenzo Stoico, Carlo Centofanti, Giacomo Valente, Luigi Pomante, Romina Eramo.
> *Preprint submitted to Elsevier* (publication details to be updated once available).

It contains the two open-source frameworks described in the paper — **SLIDE-x** and
**SLIDE-x-ML** — the containerized MLOps stack that operationalizes them, the raw dataset
inputs, the scripts that run the paper's experiments (E1–E6), and the exported experiment
artifacts (CSV reports) that back the paper's tables and figures.

> **Scope note.** The paper studies **26 platform-target predictors**: four software
> targets (`clockCycles`, `assemblyInstr`, `text`, `data`) on five SW ISAs (ARM v4T,
> ARMv6-M/Thumb, ATmega328/P, LEON3, RISC-V) and six HLS targets (`Clock_Cycles`,
> `Max_Freq`, `Area`, `Flip_Flop`, `BRAM`, `DSP`) on the Artix-7 XC7A100T. The CLI and
> framework code can train additional targets (e.g. `bss`, and further HLS metrics), but
> only the 26 in-scope predictors are reported in the paper.

---

## Table of contents

1. [Overview](#overview)
2. [Paper](#paper)
3. [Research questions and reproducible results](#research-questions-and-reproducible-results)
4. [Architecture](#architecture)
5. [Repository structure](#repository-structure)
6. [Requirements](#requirements)
7. [Quick start](#quick-start)
8. [Full reproduction workflow](#full-reproduction-workflow)
9. [Reproducing paper tables and figures](#reproducing-paper-tables-and-figures)
10. [Data, models and experimental artifacts](#data-models-and-experimental-artifacts)
11. [Configuration](#configuration)
12. [Outputs](#outputs)
13. [Reproducibility notes](#reproducibility-notes)
14. [Troubleshooting](#troubleshooting)
15. [Citation, license and contacts](#citation-license-and-contacts)

---

## Overview

Hardware/software (HW/SW) co-design of embedded systems requires repeatedly evaluating
candidate mappings and configurations through tool-driven pipelines — profiling,
compilation, Instruction-Set Simulation (ISS), and High-Level Synthesis (HLS). These
evaluations are expensive, which limits the breadth and speed of Design-Space Exploration
(DSE). SLIDE-x-MLOps replaces many of those evaluations with **machine-learning surrogate
predictors** while keeping the authoritative toolchain in the loop:

- **Slow path** — the authoritative toolchain (compiler / ISS / HLS) produces the reference
  labels used for training and for final validation.
- **Fast path** — only the target-independent feature extraction is executed, and a
  *qualified* predictor estimates the metric, avoiding the expensive tool call during
  exploration.

The two frameworks are:

- **SLIDE-x** — automated dataset generation: input generation, static analysis, profiling,
  compilation, ISS, and HLS across heterogeneous SW ISAs and one FPGA target.
- **SLIDE-x-ML** — the ML lifecycle: ingestion, data validation, feature engineering,
  single-target model training and selection, ground-truth evaluation, model
  registration/serving, monitoring (drift detection), and controlled retraining.

The MLOps contribution is treating predictors as **lifecycle-managed components** —
versioned data/models, leakage-aware evaluation, fast/slow-path routing, drift monitoring,
and retraining — rather than as one-off offline artifacts.

## Paper

- **Title:** Towards Data and Machine Learning Operations for Hardware/Software Co-Design of
  Embedded Systems
- **Authors:** Vittoriano Muttillo (University of Teramo), Vincenzo Stoico (Vrije
  Universiteit Amsterdam), Carlo Centofanti, Giacomo Valente, Luigi Pomante (University of
  L'Aquila), Romina Eramo (University of Teramo)
- **Status:** Preprint submitted to Elsevier. **No DOI is assigned yet**; the bibliographic
  fields below are placeholders to be updated on acceptance.

### How to cite

```bibtex
@article{muttillo_slidex_mlops,
  title   = {Towards Data and Machine Learning Operations for Hardware/Software
             Co-Design of Embedded Systems},
  author  = {Muttillo, Vittoriano and Stoico, Vincenzo and Centofanti, Carlo and
             Valente, Giacomo and Pomante, Luigi and Eramo, Romina},
  journal = {Preprint submitted to Elsevier},
  year    = {2026},
  note    = {Publication details (journal, volume, DOI) to be updated on acceptance}
}
```

## Research questions and reproducible results

The paper answers three evaluation research questions. The table maps each RQ / experiment
to the entry point in this repository; full commands are in the
[Full reproduction workflow](#full-reproduction-workflow).

| RQ | Experiment | What it measures | Entry point in this repo |
|----|-----------|------------------|--------------------------|
| Eval-RQ₁ | **E1** Accuracy on held-out functions | MAE, RMSE, R², NRMSE, ranking (REL/ρ/τ) per predictor | `slidex-ml full-pipeline <isa> --profile all` → `repos/SLIDE-x-ML/reports/<isa>/` |
| Eval-RQ₁ | **E2** Leakage stress test | random split vs function-held-out split | `repos/SLIDE-x-ML/scripts_paper/run_random_split.py <isa>` → `reports/<isa>-random/` |
| Eval-RQ₁ | **E3** Feature-provenance audit | engineered-feature runs (leakage diagnostic) | `repos/SLIDE-x-ML/scripts_paper/run_feature_ablation.py <isa>` → `reports/<isa>-engineered/` |
| Eval-RQ₁ | **E4** Ranking utility | REL, Spearman ρ, Kendall τ (computed from E1 predictions) | paper extraction scripts (see below) reading `reports/<isa>/` |
| Eval-RQ₂ | **E5** Speedup / break-even | Tₜᵣₐᵢₙ, T_fast, Tₜₒₒₗ, S(K), K* | timing logs in each `reports/<isa>/*_pipeline_timing.csv` + SLIDE-x timing CSVs |
| Eval-RQ₃ | **E6** Drift + retraining | pre/post-retraining error on aligned rows, drift share | `repos/SLIDE-x-ML/scripts_paper/run_shift_experiment.py <isa>` → `reports/<isa>-{preshift,postshift,drift}/` |

The scripts above are strictly sequential (they share MinIO "latest file" state). Wrappers
that run the whole campaign are provided in
[`repos/SLIDE-x-ML/scripts_paper/`](repos/SLIDE-x-ML/scripts_paper/).

> **Important.** This repository produces the **experiment artifacts** (the per-ISA CSV
> reports under `repos/SLIDE-x-ML/reports/`). The paper's **LaTeX tables and figures** are
> produced by a separate extraction step that reads those reports. Those extraction scripts
> live with the paper sources, not in this code repository — see
> [Reproducing paper tables and figures](#reproducing-paper-tables-and-figures).

## Architecture

The platform is organized into three layers and a containerized service mesh
(see [`docs/architecture/approach.md`](docs/architecture/approach.md) for the full
description and diagrams):

- **SLIDE-x** (slow-path data generation) — `repos/SLIDE-x/` (read-only simulator framework)
  and the ingestion/dataset code under `repos/SLIDE-x-ML/SLIDE-x-00-Ingestion/`.
- **SLIDE-x-ML** (ML lifecycle engine) — `repos/SLIDE-x-ML/services/` with the
  `slidex-ml` CLI (`repos/SLIDE-x-ML/cli/main.py`).
- **MLOps platform** (orchestration, storage, registry, serving, monitoring) — declared in
  [`docker-compose.yml`](docker-compose.yml).

| Service | Role | Port |
|---------|------|------|
| PostgreSQL | Metadata, dataset/split lineage, monitoring records | 5432 |
| MinIO | Object storage (raw, cleaned, features, splits, reports, mlflow) | 9000 / 9001 |
| Redis | Feature/prediction cache, Feast online store | 6379 |
| MLflow | Experiment tracking + model registry | 5000 |
| Feast | Feature store (offline + online) | 6566 |
| Airflow | Workflow orchestration (DAGs) | 8081 |
| FastAPI (`api`) | Control/metadata/prediction endpoints | 8000 |
| BentoML (`serving`) | Serving-oriented model packaging | 3000 |
| `slidex-ml` | ML pipeline CLI runner | — |
| `worker` | `slidex` CLI runner (main `src/` library) | — |

Data generation → feature extraction → training → held-out evaluation → registry/serving →
monitoring → retraining are the pipeline stages; the single-target strategy trains one
model per `(platform, target)` pair.

## Repository structure

```
slide-x-mlops/
├── README.md                     # This file (replication-package entry point)
├── LICENSE                       # GPL-3.0
├── docker-compose.yml            # 12-service MLOps stack
├── Makefile                      # Linux/macOS/WSL commands
├── commands.ps1                  # Windows PowerShell commands
├── pyproject.toml                # Main library (src/slidex) packaging & tooling
├── .env.example                  # Environment-variable template (no secrets)
├── docs/                         # Detailed documentation (see docs/README.md)
├── src/                          # Main orchestration library (slidex) + FastAPI
├── docker/                       # Container definitions (airflow, api, mlflow, serving, worker)
├── orchestration/airflow/dags/   # Main-orchestrator Airflow DAGs
├── infrastructure/               # PostgreSQL / MinIO / Redis init scripts & config
├── configs/                      # Runtime configuration (placeholder-tracked)
├── data/                         # Local data cache (populated at runtime)
├── monitoring/                   # Monitoring reports (populated at runtime)
└── repos/
    ├── SLIDE-x/                   # HW/SW simulator framework (READ-ONLY)
    ├── SLIDE-x-ML/               # ML pipeline: CLI, services, DAGs, dataset, reports
    │   ├── cli/main.py           #   slidex-ml CLI entry point
    │   ├── services/             #   ingestion / validation / feature_eng / training / eval / inference
    │   ├── scripts_paper/        #   E1–E6 experiment drivers (paper reproduction)
    │   ├── reports/              #   EXPORTED experiment artifacts (paper tables/figures source)
    │   ├── SLIDE-x-00-Ingestion/ #   raw dataset CSVs (large; see notes)
    │   └── config/settings.py    #   ISAs, targets, model catalog, thresholds
    └── tsim-eval/                 # TSIM LEON3 simulator distribution
```

Each significant directory carries its own `README.md` describing its role, inputs, and
outputs.

## Requirements

Everything runs in containers, so the only host requirement for running the pipeline is
**Docker**. Different reproduction goals have different needs:

- **Inspect already-exported results** (read the CSV reports under
  `repos/SLIDE-x-ML/reports/`): any environment with Python 3.11 + `pandas` — no Docker.
- **Retrain models from the prepared dataset**: Docker Desktop / Engine + Docker Compose,
  ≥ 16 GB RAM allocated to Docker, ≥ 50 GB free disk (the `slidex-ml` image is ~4.75 GB).
- **Regenerate the raw dataset from source**: additionally requires the SLIDE-x toolchain
  (GCC cross-compilers, ISS backends — SimulAVR, TSIM, thumbulator, armulator, Spike — and
  PandA-Bambu HLS). These are external tools; see
  [`docs/architecture/approach.md`](docs/architecture/approach.md).

Software versions (from `pyproject.toml` and the Dockerfiles): Python 3.11,
scikit-learn 1.5.1, pandas 2.2.3, numpy 1.26.4, MLflow 2.15.1, Feast 0.39.1,
Evidently 0.4.30, FastAPI 0.111.0, Airflow 2.9.3, plus XGBoost / LightGBM / CatBoost.

Reference environment used in the paper: Intel Core i9-11950H (8c/16t),
Windows 10 with Docker Desktop.

## Quick start

```bash
# 1. clone
git clone <repository-url> slide-x-mlops
cd slide-x-mlops

# 2. configure environment (defaults work out of the box for local use)
cp .env.example .env

# 3. build and start the core services + the ML pipeline container
docker-compose build slidex-ml
docker-compose up -d postgres minio redis mlflow minio-init

# 4. smoke test: single ISA, single target, fastest profile (~1 min)
docker-compose run --rm --no-deps slidex-ml \
    slidex-ml full-pipeline arm --profile quick --target clockCycles

# 5. inspect the generated reports on the host
ls repos/SLIDE-x-ML/reports/arm/
```

On Windows, the equivalent commands are wrapped in [`commands.ps1`](commands.ps1)
(e.g. `.\commands.ps1 up`, `.\commands.ps1 slidex-ml-pipeline -ISA arm`). See
[`docs/installation-windows.md`](docs/installation-windows.md) and
[`docs/installation-linux.md`](docs/installation-linux.md).

## Full reproduction workflow

All commands assume the core services are up (`docker-compose up -d postgres minio redis
mlflow minio-init`). Runtimes below are indicative on the reference environment.

1. **Per-ISA end-to-end run (E1)** — merges the 4 raw CSVs, splits by `FUNCTION`
   (leakage-aware held-out ground truth), uploads to MinIO, prepares train/val/test
   parquet, trains the 9-model catalog per target, evaluates all models on ground truth,
   and writes CSV reports. ~2–3 h per SW ISA, ~6–7 h for Artix-7 (9 HLS targets):

   ```bash
   docker-compose run --rm --no-deps slidex-ml slidex-ml full-pipeline arm    --profile all
   docker-compose run --rm --no-deps slidex-ml slidex-ml full-pipeline thumb  --profile all
   docker-compose run --rm --no-deps slidex-ml slidex-ml full-pipeline atmega --profile all
   docker-compose run --rm --no-deps slidex-ml slidex-ml full-pipeline leon3  --profile all
   docker-compose run --rm --no-deps slidex-ml slidex-ml full-pipeline riscv  --profile all
   docker-compose run --rm --no-deps slidex-ml slidex-ml full-pipeline artix7 --profile all
   ```

2. **E2 — random-split leakage stress test** (per ISA → `reports/<isa>-random/`):

   ```bash
   docker-compose run --rm --no-deps slidex-ml \
       python /app/scripts_paper/run_random_split.py arm --profile all
   ```

3. **E3 — engineered-feature provenance audit** (per ISA → `reports/<isa>-engineered/`).
   These runs are reported as a **negative result / leakage diagnostic** and are excluded
   from the main scorecard:

   ```bash
   docker-compose run --rm --no-deps slidex-ml \
       python /app/scripts_paper/run_feature_ablation.py arm --profile all
   ```

4. **E6 — drift + retraining under controlled workload shift** (per ISA →
   `reports/<isa>-preshift/`, `-postshift/`, `-drift/`):

   ```bash
   docker-compose run --rm --no-deps slidex-ml \
       python /app/scripts_paper/run_shift_experiment.py arm --profile all
   ```

5. **Train-set statistics (constant baselines)**, run right after each ISA's E1 while its
   splits are the latest in MinIO:

   ```bash
   docker-compose run --rm --no-deps slidex-ml \
       python /app/scripts_paper/export_train_stats.py arm
   ```

Because all pipeline runs share MinIO "most-recent-file" state, **they must run strictly
sequentially**, never in parallel. The convenience wrappers in
[`repos/SLIDE-x-ML/scripts_paper/`](repos/SLIDE-x-ML/scripts_paper/) enforce this ordering
and are resumable after an interruption (`resume_experiments.sh`,
`rerun_e2e3e6_all_isas.sh`, `part2b_remaining_isas.sh`).

E4 (ranking) and E5 (speedup) require **no extra training**: E4 is computed from the E1
ground-truth predictions, and E5 from the pipeline timing logs plus the SLIDE-x
per-candidate timing CSVs under
`repos/SLIDE-x-ML/SLIDE-x-00-Ingestion/Collect_Raw_Data_AND_Clean/timing/`.

## Reproducing paper tables and figures

This repository regenerates the **experiment artifacts** under
`repos/SLIDE-x-ML/reports/`. The paper's LaTeX **tables** and **figures** are then produced
by a separate extraction step that reads those reports (dataset summary, RQ1 accuracy,
RQ1 ranking, model post-hoc, RQ2 speedup, RQ3 drift/recovery, null-hypothesis table, and
the enhanced figures). That extraction step ships with the **paper LaTeX sources**, not
with this code repository.

| Paper artifact | Source reports (this repo) | Produced by (paper extraction) |
|----------------|----------------------------|--------------------------------|
| Table 3 (dataset summary) | raw CSVs in `SLIDE-x-00-Ingestion/.../dataset/` | `01_dataset_summary.py` |
| Table 6 / Figure 8 (RQ1 accuracy) | `reports/<isa>/*_groundtruth_all_models.csv` | `02_rq1_accuracy.py` |
| Figure 9 (E2 leakage optimism) | `reports/<isa>/` vs `reports/<isa>-random/` | `04_rq1_split_ablation.py` |
| Table 6 ranking cols / Figure 10 (E4) | `reports/<isa>/*_groundtruth_predictions.csv` | `03_rq1_ranking.py` |
| Table 8 / Figures 14–15 (RQ2 speedup) | `reports/<isa>/*_pipeline_timing.csv` + timing CSVs | `05_rq2_speedup.py` |
| Tables 9–10 / Figure 16 (RQ3) | `reports/<isa>-preshift/`, `-postshift/`, `-drift/` | `06_rq3_drift.py` |

> If you only have this code repository, you can regenerate every file under `reports/`
> using the commands in the previous section, but reproducing the exact LaTeX tables and
> figures additionally requires the paper's extraction scripts. This dependency is stated
> explicitly rather than shipped as a broken path.

## Data, models and experimental artifacts

- **Raw dataset** — `repos/SLIDE-x-ML/SLIDE-x-00-Ingestion/Collect_Raw_Data_AND_Clean/dataset/`
  (four CSVs per ISA: `KERNEL`/`RECIPE` × `DECIMAL`/`INT`). **~2.4 GB.**
- **SLIDE-x per-candidate timing** — `.../Collect_Raw_Data_AND_Clean/timing/` (used by E5).
- **Exported reports** — `repos/SLIDE-x-ML/reports/<run>/` where `<run>` is `<isa>` (E1),
  `<isa>-random` (E2), `<isa>-engineered` (E3), `<isa>-preshift`/`-postshift`/`-drift`
  (E6). **~1.5 GB.** Each run directory holds per-target training results, ground-truth
  all-models metrics, per-sample predictions, categorical breakdowns, best-model summaries,
  and pipeline timing.
- **Trained models** — registered in MLflow (backed by PostgreSQL + MinIO) and, optionally,
  packaged via BentoML; they are produced at runtime and are not committed as loose files.

**Committed to Git:** the SLIDE-x timing CSVs (~2.6 MB, needed for E5), all source code,
configuration, and per-folder READMEs. **Not committed (git-ignored, too large for GitHub):**
the raw `dataset/` (~2.4 GB) and the `reports/` (~1.5 GB) — see the size note below.
**Generated at runtime (not versioned):** MinIO buckets, MLflow runs, parquet splits, and
BentoML models.

> **Size caveat.** The raw dataset (~2.4 GB) and reports (~1.5 GB) contain individual files
> above GitHub's 100 MB hard limit, so their content is **git-ignored** (each folder keeps
> only a tracked `README.md`). Distribute them via **Git LFS** or an **external archive
> (e.g. Zenodo)** and add the link in
> [`repos/SLIDE-x-ML/SLIDE-x-00-Ingestion/Collect_Raw_Data_AND_Clean/dataset/README.md`](repos/SLIDE-x-ML/SLIDE-x-00-Ingestion/Collect_Raw_Data_AND_Clean/dataset/README.md)
> and [`repos/SLIDE-x-ML/reports/README.md`](repos/SLIDE-x-ML/reports/README.md). Every file
> under `reports/` can also be regenerated locally with the commands above.

## Configuration

- **Environment variables** — [`.env.example`](.env.example) (copy to `.env`). Contains
  only local, non-secret defaults (MinIO `minioadmin`, PostgreSQL `mlops`). **Do not** use
  these credentials outside a local sandbox.
- **ISAs, targets, model catalog, thresholds** — `repos/SLIDE-x-ML/config/settings.py`
  (5-fold CV, 60/20/20 split, `random_state=42`, drift trigger 30 % drifted columns,
  outlier Z-score 3.0).
- **Training profiles / model config** — `repos/SLIDE-x-ML/config/models_config.yaml`
  defines the profiles `quick`, `linear`, `boosting`, `ensemble`, `all`, `full_light`;
  the profile `full` is special-cased in the trainer to train the complete model catalog.
  The paper uses `--profile all` (the 9-model catalog) for the reported results.

## Outputs

| Output | Location |
|--------|----------|
| Per-target training results, GT metrics, predictions, breakdowns, timing | `repos/SLIDE-x-ML/reports/<run>/` (host bind-mount) |
| Datasets, splits, features, model artifacts | MinIO buckets (`raw`, `cleaned`, `features`, `splits`, `artifacts`, `reports`, `mlflow`) |
| Experiment tracking, metrics, model registry | MLflow (http://localhost:5000) |
| Drift reports (JSON/HTML) | `repos/SLIDE-x-ML/reports/<isa>-drift/` |
| Service dashboards | Airflow 8081, MinIO console 9001, API docs 8000/docs |

## Reproducibility notes

- **Determinism.** Splits and shift partitions use a fixed seed (`random_state=42`;
  shift split seed 42). Cross-validation is 5-fold on the training split.
- **Model selection is frozen on validation** before the ground-truth set is inspected;
  the GT set is used only for final evaluation and model-family auditing, never for
  selection.
- **Leakage control.** The evaluation is function-held-out (complete functions reserved as
  ground truth). All preprocessing/feature-selection is fitted on the training split only.
  A feature-provenance gate excludes any feature derived from a slow-path response (see E3).
- **Sequential execution.** Pipeline runs share MinIO "latest file" state and must not run
  concurrently; concurrent heavy runs additionally cause a LightGBM livelock on the
  reference machine.
- **Limits of reproducibility.** Exact wall-clock timings (E5) are environment-dependent —
  the reported `T_train`/`T_fast`/`T_tool` and the break-even formula let you recompute the
  curves for a different machine. Regenerating the raw dataset requires external ISS/HLS
  toolchains that are not redistributed here.
- **Large artifacts.** The raw dataset (~2.4 GB) and `reports/` (~1.5 GB) are git-ignored
  (they exceed GitHub's file/repo limits); distribute them via Git LFS or an external
  archive (e.g. Zenodo). The folders retain a tracked `README.md` with retrieval
  instructions, and `reports/` is fully regenerable from the commands above.

## Troubleshooting

- **Docker not reachable / services unhealthy after reboot** — start Docker Desktop, then
  `docker-compose up -d postgres minio redis mlflow minio-init` and check
  `docker-compose ps` (postgres/minio/redis must be `healthy`).
- **`slidex-ingestion` image pull fails during `docker-compose run`** — that service builds
  `FROM hepsycode/slide-x:1.0` and requires network access to Docker Hub; use
  `--no-deps` (as in the commands above) to avoid pulling it when you only need `slidex-ml`.
- **Pipeline appears stuck at high CPU** — heavy training phases (gradient boosting /
  cross-validation) can run for minutes without log output; a container at >100 % CPU is
  working, not hung. Run experiments strictly sequentially.
- **"No training data found in splits/"** — a per-ISA `full-pipeline` prepares its own
  splits; run the full command rather than `train`/`evaluate` in isolation.

## Citation, license and contacts

- **Cite** the paper using the BibTeX entry in [Paper](#paper) (update on acceptance).
- **License:** **GPL-3.0** — see [`LICENSE`](LICENSE) (also declared in `pyproject.toml`
  and shipped in `repos/SLIDE-x-ML/LICENSE`). The read-only `repos/SLIDE-x/` simulator and
  `repos/tsim-eval/` carry their own upstream licenses; third-party ISS/HLS tools are used
  under their respective licenses.
- **Contacts:** vmuttillo@unite.it, v.stoico@vu.nl, carlo.centofanti1@univaq.it,
  giacomo.valente@univaq.it, luigi.pomante@univaq.it, reramo@unite.it.
