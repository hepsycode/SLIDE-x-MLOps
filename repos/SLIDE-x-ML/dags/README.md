# `dags/` — SLIDE-x-ML Airflow DAGs

Airflow DAGs that orchestrate the SLIDE-x-ML lifecycle as an alternative to the `slidex-ml`
CLI. They are mounted into the `airflow` container (see
[`../../../docker-compose.yml`](../../../docker-compose.yml)) and appear in the Airflow UI at
http://localhost:8081 (`airflow` / `airflow`). All DAGs are **manual-trigger** (no schedule)
unless noted.

> For **reproducing the paper** (E1–E6), use the CLI / `scripts_paper` entry points
> documented in the [root README](../../../README.md) — they are the primary, deterministic
> path. These DAGs wrap the same services for orchestrated/scheduled operation.

| DAG file | `dag_id` | Purpose |
|----------|----------|---------|
| `ingestion_dag.py` | `slidex_ingestion` | Merge raw CSVs, clean/validate, split by `FUNCTION`, upload to MinIO. |
| `feature_engineering_dag.py` | `slidex_feature_engineering` | Feature creation, analysis, and training-only selection. |
| `training_dag.py` | `slidex_training` | Single-target AutoML training (model catalog + CV). Iterates over all valid targets for the ISA when `target=None`. |
| `evaluation_dag.py` | `slidex_evaluation` | Held-out ground-truth evaluation and model-family auditing. Iterates over all targets when `target=None`. |
| `model_monitoring_dag.py` | *(monitoring)* | Drift detection and data-quality checks (Evidently). |
| `full_pipeline_dag.py` | `slidex_full_pipeline` | End-to-end DAG that triggers `slidex_ingestion` → `slidex_feature_engineering` → `slidex_training` → `slidex_evaluation`. |

## Target modes

When a DAG's `target` parameter is `None` (default), training/evaluation automatically
iterate over **all valid targets** for the ISA (5 SW targets, or 9 for the `artix7` HW
target). The paper reports a subset of these (26 in-scope predictors — see the root README).

**Inputs:** raw dataset in MinIO, `../config/settings.py`.
**Outputs:** MinIO artifacts, MLflow runs/models, CSV reports under
[`../reports/`](../reports/).
