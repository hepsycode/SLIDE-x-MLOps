# SLIDE-x-ML documentation

Technical documentation for the **SLIDE-x-ML** framework — the ML lifecycle engine of the
SLIDE-x-MLOps workflow. Start from the [SLIDE-x-ML README](../README.md) for the CLI and a
quick tour; use the guides below for depth. The repository-level
[root README](../../../README.md) covers how to reproduce the paper (experiments E1–E6).

## Guides

| Document | What it covers |
|----------|----------------|
| [architecture.md](architecture.md) | End-to-end architecture: the slow/fast execution paths, the six pipeline stages, the container services, and the storage/lineage layout (MinIO buckets + PostgreSQL schemas). |
| [data-contract.md](data-contract.md) | Formal data contract: dataset layout, the leakage-aware `FUNCTION` split, feature families and their sources, metadata/target columns, the feature-provenance (leakage) gate, and data-quality rules. |
| [data-preparation.md](data-preparation.md) | Slow-path data generation: run the SLIDE-x simulation, aggregate the outputs, split, and upload to MinIO. |
| [training.md](training.md) | Model training: profiles, custom configs, single-model runs, the model catalog, and selection/registration. |
| [inference.md](inference.md) | Fast-path inference (batch / from-CSV) and incremental retraining + degradation monitoring. |
| [serving-bentoml.md](serving-bentoml.md) | Packaging, exporting, building, and serving promoted models with BentoML. |

## Suggested reading order

1. **[architecture.md](architecture.md)** — the big picture and the two execution paths.
2. **[data-contract.md](data-contract.md)** — what the data looks like and how it is split.
3. **[data-preparation.md](data-preparation.md)** — how to (re)generate the data.
4. **[training.md](training.md)** → **[inference.md](inference.md)** → **[serving-bentoml.md](serving-bentoml.md)** — the model lifecycle.

All documentation is in English and reflects the implemented CLI and services; where a topic
is specific to the paper's evaluation, it links to the [root README](../../../README.md).
