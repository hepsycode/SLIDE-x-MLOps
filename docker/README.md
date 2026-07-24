# `docker/` — Container image definitions

Dockerfiles for the services declared in [`../docker-compose.yml`](../docker-compose.yml).
Images are built with `docker-compose build` (or per-service, e.g.
`docker-compose build slidex-ml`).

| Dockerfile | Service | Purpose |
|------------|---------|---------|
| `airflow/Dockerfile` | `airflow` | Apache Airflow 2.9.3 orchestrator (mounts `../orchestration/airflow/dags`). |
| `api/Dockerfile` | `api` | FastAPI server built from [`../src/`](../src/). |
| `mlflow/Dockerfile` | `mlflow` | MLflow tracking server + model registry (PostgreSQL backend, MinIO artifacts). |
| `serving/Dockerfile` | `serving` | BentoML model-serving service. |
| `worker/Dockerfile` | `worker` | CLI runner for the `slidex` library ([`../src/`](../src/)). |
| `slidex-ingestion/Dockerfile` | `slidex-ingestion` | SLIDE-x simulator image (`FROM hepsycode/slide-x:1.0`, `profile: pipeline`); requires Docker Hub access to build/pull. |

The `slidex-ml` service (the paper's ML pipeline) is built from its own Dockerfile at
[`../repos/SLIDE-x-ML/Dockerfile`](../repos/SLIDE-x-ML/Dockerfile), not from this folder.

**Inputs:** application code (bind-mounted or copied), Python dependencies.
**Outputs:** container images used by the compose stack.
