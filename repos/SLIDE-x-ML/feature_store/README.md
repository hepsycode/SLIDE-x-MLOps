# `feature_store/` — Feast feature-store definitions

Feast feature-store repository that provides **train/serve consistency**: the same feature
definitions materialized offline for training are looked up online for low-latency fast-path
inference. Backed by MinIO (offline registry/sources) and Redis (online store).

| File | Role |
|------|------|
| `feature_store.yaml` | Feast config: project `slidex_ml`, registry at `s3://slidex/feast/registry.pb`, `file` offline store, `redis` online store (`redis://redis:6379`). |
| `entities.py` | Entity definitions (e.g. `benchmark_sample`) — the join keys for feature views. |
| `features.py` | `FeatureView`s over the parquet feature sources exported to MinIO (`s3://slidex/features/{isa}/latest/...`): Halstead, structural, and derived feature groups. |

## Role in the workflow

- **Offline** materializations feed training and batch evaluation.
- **Online** lookups (Redis-cached) serve the fast path during design-space exploration.
- Feature definitions are versioned here and applied with `feast apply` (the `feast`
  service in [`../../../docker-compose.yml`](../../../docker-compose.yml), or the main
  library's `slidex feast-apply`).

**Inputs:** feature parquet files in MinIO produced by the feature-engineering stage.
**Outputs:** the Feast registry and the online feature store.

> The feature store is part of the operational serving path. It is **not required** to
> reproduce the paper's offline results (E1–E6), which read features directly from the
> pipeline splits; see the [root README](../../../README.md).
