# `src/` — Main orchestration library (`slidex`) and REST API

Python package for the core orchestration library (`slidex`) and the FastAPI application.
It is installed into the `worker` and `api` containers (`pip install -e .`, see
[`../pyproject.toml`](../pyproject.toml)) and exposes the `slidex` CLI
(`slidex = slidex.cli.main:main`).

> This is the **main-project library**. The paper's experiment pipeline (E1–E6) is driven
> by the separate **SLIDE-x-ML** service under
> [`../repos/SLIDE-x-ML/`](../repos/SLIDE-x-ML/) via its own `slidex-ml` CLI. Both share the
> same backing services (PostgreSQL, MinIO, MLflow, Redis, Feast).

## Layout

| Path | Role |
|------|------|
| `api/main.py`, `api/routes/` | FastAPI app: `data`, `features`, `models`, `inference`, `monitoring` routes (Swagger at `:8000/docs`). |
| `slidex/cli/main.py` | `slidex` CLI (ingest, clean, split, feature engineering/selection, train, promote, detect-drift, run-pipeline). |
| `slidex/config/` | Settings and Pydantic schemas. |
| `slidex/data/` | Ingestion, cleaning, splitting, loaders. |
| `slidex/features/` | Feature engineering, selection, Redis cache, Feast repo (`feast_repo/`). |
| `slidex/models/` | Model registry, evaluation, promotion, trainers (`trainers/`). |
| `slidex/monitoring/` | Drift detection (Evidently) and data-quality checks. |
| `slidex/serving/` | Inference service. |

## Inputs / outputs

- **Inputs:** raw/processed data in MinIO, configuration from environment variables
  (see [`../.env.example`](../.env.example)).
- **Outputs:** MLflow runs/models, PostgreSQL metadata, MinIO artifacts, monitoring
  reports.

## Entry points

- Library CLI: `docker-compose run --rm worker python -m slidex.cli.main --help`
- API: `docker-compose up -d api` → http://localhost:8000/docs

See the [root README](../README.md) for the full workflow.
