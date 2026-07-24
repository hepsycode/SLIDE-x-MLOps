# `services/` — SLIDE-x-ML pipeline services

Service-oriented decomposition of the SLIDE-x-ML lifecycle. Each subpackage implements one
stage of the pipeline invoked by the `slidex-ml` CLI ([`../cli/main.py`](../cli/main.py))
and by the paper drivers in [`../scripts_paper/`](../scripts_paper/).

| Service | Key components | Role |
|---------|----------------|------|
| `ingestion/` | `DataLoader`, CSV parsers | Parse CSVs, detect ISA, upload to MinIO (raw/cleaned/features/splits), Parquet I/O, versioning. |
| `validation/` | `DataCleaner`, `QualityChecker` | Type coercion, outlier removal (Z-score), missing-value handling, schema/data-contract checks, `split_features_target` (leakage-safe feature/target split). |
| `feature_engineering/` | `FeatureEngineer`, `FeatureSelector`, `DataSplitter` | Halstead/complexity-derived features, importance-based selection, train/val/test split. |
| `training/` | `AutoMLTrainer`, `ModelRegistry` | Train the model catalog with CV, MLflow logging, best-model selection, versioning/promotion. |
| `evaluation/` | `ModelEvaluator` | Held-out ground-truth evaluation, categorical breakdowns, baseline comparison. |
| `inference/` | `ModelPredictor` | Production model loading, prediction serving, Redis caching. |
| `pipeline/` | `PipelineOrchestrator` | The end-to-end `full-pipeline` orchestration (Steps 1–6); subclassed by the E2/E3/E6 variants. |
| `aggregation/`, `serving/` | notebook aggregator, serving helpers | CSV merge/upload; BentoML serving support. |

**Inputs:** raw dataset CSVs, MinIO buckets, `config/settings.py`.
**Outputs:** MinIO artifacts, MLflow runs/models, the CSV reports under
[`../reports/`](../reports/).
