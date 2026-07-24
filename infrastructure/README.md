# `infrastructure/` — Service initialization scripts

One-time initialization for the backing services, executed when the compose stack first
starts (see [`../docker-compose.yml`](../docker-compose.yml)).

| Path | Role |
|------|------|
| `postgres/init/01-databases.sql` | Creates the databases. |
| `postgres/init/02-schemas.sql` | Schemas: `data`, `features`, `experiments`, `monitoring`. |
| `postgres/init/03-tables.sql` | Tables for ingestion runs, splits, ground truth, feature registry, training runs, model versions, drift/quality checks. |
| `minio/policies/init-buckets.sh` | Creates MinIO buckets: `raw`, `cleaned`, `features`, `splits`, `artifacts`, `reports`, `mlflow` (run by the `minio-init` service). |
| `redis/redis.conf` | Redis configuration (cache / Feast online store). |

These scripts run automatically; they are not invoked manually during reproduction.
Connection defaults come from [`../.env.example`](../.env.example).
