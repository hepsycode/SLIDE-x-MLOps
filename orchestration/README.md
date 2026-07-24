# `orchestration/` — Airflow DAGs (main orchestrator)

Airflow DAGs for the main-project (`slidex`) orchestrator. They are mounted into the
`airflow` container (see [`../docker-compose.yml`](../docker-compose.yml)) and visible in
the Airflow UI at http://localhost:8081 (`airflow` / `airflow`).

| DAG file | Purpose |
|----------|---------|
| `airflow/dags/training_pipeline_dag.py` | Ingestion → feature engineering → training → evaluation → promotion. |
| `airflow/dags/inference_pipeline_dag.py` | Batch/online inference and monitoring. |

> The **SLIDE-x-ML** service ships its own DAGs under
> [`../repos/SLIDE-x-ML/dags/`](../repos/SLIDE-x-ML/dags/) (ingestion, feature engineering,
> training, evaluation, full pipeline). For the paper experiments (E1–E6) the DAGs are not
> required — the `slidex-ml` CLI (see the [root README](../README.md)) is the primary,
> reproducible entry point; the DAGs are the orchestrated alternative.

**Inputs:** data/config in the shared services (PostgreSQL, MinIO, MLflow).
**Outputs:** the same artifacts as the CLI pipeline (models, metrics, reports).
