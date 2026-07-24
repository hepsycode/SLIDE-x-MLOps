# SLIDE-x-ML architecture

How the SLIDE-x-ML framework is built and how a run flows through it. This document describes
the **implemented** system (as wired in [`../../../docker-compose.yml`](../../../docker-compose.yml)
and the `services/` code); the paper's reproduction workflow is in the
[root README](../../../README.md).

## Contents

1. [Design principles](#design-principles)
2. [Two execution paths](#two-execution-paths)
3. [Pipeline stages](#pipeline-stages)
4. [Services and containers](#services-and-containers)
5. [Storage and lineage](#storage-and-lineage)
6. [Orchestration (Airflow DAGs)](#orchestration-airflow-dags)
7. [Reproducibility hooks](#reproducibility-hooks)

## Design principles

- **Single-target modeling.** One regressor is trained per `(platform, target)` pair, not a
  multi-output model. Metrics differ in scale, noise, and sparsity, and can favour different
  regressor families; single-target models are also versioned, promoted, rolled back, and
  retrained independently.
- **Leakage-aware evaluation.** Complete `FUNCTION`s are reserved as a held-out ground-truth
  (GT) set that is never used for preprocessing, feature selection, or model selection. This
  measures transfer to *unseen kernels* rather than interpolation among configurations of
  known functions.
- **Feature provenance gate.** Any feature that depends on a slow-path response (e.g. the
  cycle-derived ratios `cc4cs`/`cc4ir`/`cc4ssa`/`cc4opt`) is excluded from deployable models,
  because it is unavailable before the tool call the predictor is meant to replace.
- **Governed lifecycle.** Data, splits, features, models, reports, and drift decisions are
  versioned assets (MinIO + PostgreSQL + MLflow), not one-off outputs.

## Two execution paths

| Path | What runs | Produces | Used for |
|------|-----------|----------|----------|
| **Slow path** | Compiler / ISS / HLS via SLIDE-x | Reference labels (ground truth) | Training data and final validation |
| **Fast path** | Feature extraction only + model inference | Predicted metric | Accelerated design-space exploration |

The fast path avoids the expensive tool call; the slow path remains the authority for final
qualification. Experiment **E5** (root README) quantifies the resulting speedup and
break-even point.

## Pipeline stages

The end-to-end run is orchestrated by `services/pipeline/PipelineOrchestrator`
(`slidex-ml full-pipeline <isa>`), in six steps:

| # | Stage | Service module | Key inputs → outputs |
|---|-------|----------------|----------------------|
| 1 | **Ingestion & FUNCTION split** | `services/ingestion` | Merge the 4 raw CSVs → split by `FUNCTION` into train/test vs held-out ground truth. |
| 2 | **Upload to MinIO** | `services/aggregation`, `services/ingestion` | Timestamped `raw/<isa>/…` train_test + ground_truth CSVs. |
| 3 | **Prepare training splits** | `services/ingestion` | Train/val/test **60/20/20** parquet (`random_state=42`) → `splits/<isa>/<version>/`. |
| 4 | **Train all targets** | `services/training` | Model catalog (9 families under `--profile all`) with 5-fold CV, MLflow logging, best-model selection. |
| 5 | **Ground-truth evaluation (all models)** | `services/evaluation` | GT metrics for every model + per-category breakdowns (`FUNCTION`/`BOARD`/`DATA_TYPE`/`OPT_FLAG`). |
| 6 | **Reporting** | `services/evaluation` | CSV reports under [`../reports/<isa>/`](../reports/). |

`services/validation` provides the leakage-safe feature/target split
(`split_features_target`, which removes metadata + **all** target columns) and the cleaning
routines (type coercion, Z-score outlier handling, training-only missing-value imputation).
`services/inference` serves the fast path (production model loading, prediction, Redis
caching).

Experiment variants (E2/E3/E6, in [`../scripts_paper/`](../scripts_paper/)) subclass the
orchestrator and change **only** the Step-1 split/feature policy, keeping every other stage
identical.

## Services and containers

The framework runs as a **single application container** (`slidex-ml`) that invokes the
`services/` modules; the surrounding platform provides storage, tracking, orchestration, and
serving. All are declared in the repository-root `docker-compose.yml`.

| Container | Role | Port |
|-----------|------|------|
| `postgres` (postgres:16) | Metadata, dataset/split/GT lineage, feature registry, monitoring records | 5432 |
| `minio` (minio/minio) | Object storage (buckets below) | 9000 / 9001 |
| `redis` (redis:7-alpine) | Feature/prediction cache, Feast online store | 6379 |
| `mlflow` | Experiment tracking + model registry (PostgreSQL backend, MinIO artifacts) | 5000 |
| `feast` (feastdev/feature-server) | Feature store (offline MinIO + online Redis) | 6566 |
| `airflow` | Orchestration (DAGs below) | 8081 |
| `api` (FastAPI) | Control/metadata/prediction endpoints (main `slidex` library) | 8000 |
| `serving` (BentoML) | Serving-oriented packaging of promoted models | 3000 |
| `slidex-ml` | The SLIDE-x-ML CLI / pipeline runner (this framework) | — |
| `worker` | CLI runner for the main `slidex` library | — |
| `slidex-ingestion` | SLIDE-x simulator image (`profile: pipeline`) | — |

> There is **no** separate `slidex-validation` / `slidex-features` / `slidex-training`
> container: those are Python subpackages under `services/`, executed inside `slidex-ml`.

## Storage and lineage

### MinIO buckets

```
raw/        merged train_test + ground_truth CSVs per ISA/run
cleaned/    validated/cleaned data
features/   engineered feature parquet (Feast offline sources)
splits/     train/val/test parquet (per ISA/version)
artifacts/  misc pipeline artifacts
reports/    evaluation reports
mlflow/     MLflow artifact root
```

### PostgreSQL schemas and tables

Created by [`../../../infrastructure/postgres/init/`](../../../infrastructure/postgres/init/):

| Schema | Tables |
|--------|--------|
| `data` | `ingestion_runs`, `splits`, `ground_truth` |
| `features` | `registry`, `selection_runs` |
| `experiments` | `runs`, `model_versions` |
| `monitoring` | `drift_runs`, `quality_checks` |

MinIO stores the artifacts, PostgreSQL stores the structured lineage/control information, and
MLflow records the training history and model-registry stages
(`None → Staging → Production → Archived`). Together they let an experiment be reconstructed
from the raw dataset version up to the promoted model.

## Orchestration (Airflow DAGs)

DAGs under [`../dags/`](../dags/) (manual trigger), visible at http://localhost:8081:

| `dag_id` | Purpose |
|----------|---------|
| `slidex_ingestion` | Merge/clean/validate/split, upload to MinIO. |
| `slidex_feature_engineering` | Feature creation, analysis, training-only selection. |
| `slidex_training` | Single-target AutoML training (all targets when `target=None`). |
| `slidex_evaluation` | Held-out GT evaluation and model-family auditing. |
| `slidex_full_pipeline` | Triggers ingestion → feature engineering → training → evaluation. |
| *(model monitoring)* | Drift detection and data-quality checks. |

The DAGs and the `slidex-ml` CLI wrap the **same** `services/` code. For deterministic paper
reproduction, prefer the CLI / `scripts_paper` entry points (root README).

## Reproducibility hooks

- Fixed seed (`random_state=42`) for splits; deterministic (seed 42) shift partition in E6.
- 5-fold cross-validation on the training split for model-selection stability.
- Model selection frozen on **validation** MAE before the GT set is inspected.
- Every artifact is associated with its dataset version, configuration profile, and seed;
  see [`data-contract.md`](data-contract.md) for the schema and split contract.
