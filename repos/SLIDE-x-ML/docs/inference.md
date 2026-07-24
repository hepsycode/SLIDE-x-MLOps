# Inference and retraining guide

The two operational modes of SLIDE-x-ML:

- **Fast path (inference)** — feature extraction + model prediction, **no simulation**. Used
  during design-space exploration (the acceleration measured as experiment E5).
- **Slow path (training / retraining)** — the full pipeline including the simulator/HLS to
  obtain ground-truth labels, plus incremental retraining and monitoring.

## Fast path: batch inference

Predict metrics for new functions **without running the ISS/HLS**. SLIDE-x runs only input
generation + gcov + Frama-C (`SimExe = 0`), and a trained model produces the estimate.

```bash
# From a config that points SLIDE-x at the C sources and lists functions/targets
slidex-ml batch-inference inference_config.json \
    --slidex-root /root/SLIDE-x --output-dir /app/inference_results

# Or from pre-extracted features (no SLIDE-x run at all)
slidex-ml inference-from-csv features.csv arm \
    --targets "clockCycles,text,data" --output-dir ./results
```

Config template: [`../config/inference_config.example.json`](../config/inference_config.example.json).
Key fields: `benchmarkFolder`, `optFlagsArr`, `filess`, `functions`, `targets`, `isa`, and the
switches `InputGen`/`GCovExe`/`FramaCExe` = 1 with **`SimExe` = 0** (inference) or **1**
(training). Output: a timestamped predictions CSV plus a summary JSON.

> The fast path is valid only because every inference feature is available before the slow
> path (feature-provenance gate — see [data-contract.md](data-contract.md)). Predicted metrics
> accelerate screening/ranking; final candidates are still confirmed by the authoritative
> toolchain.

## Slow path: training and incremental retraining

Run the full pipeline (with `SimExe = 1`) to obtain ground truth and train models:

```bash
# Full pipeline for an ISA (see the root README for the paper's E1 command)
slidex-ml run-pipeline arm /data/raw --target clockCycles

# Incremental retraining: merge new data with recent historical splits, retrain, register
slidex-ml train-incremental arm clockCycles /minio/features/new_data.parquet \
    --max-historical 5 --profile all
```

Incremental training merges the new dataset with up to *N* most recent historical datasets so
the model retains prior knowledge while incorporating new samples; the best model (by
validation MAE) is registered to MLflow.

## Monitoring and retraining trigger

```bash
# Check whether the production model has degraded on new labeled data
slidex-ml check-degradation arm clockCycles /minio/features/new_data.parquet --threshold 0.10
```

Reports current vs baseline MAE/R² and recommends retraining when degradation exceeds the
threshold (default 10 %). The model-monitoring Airflow DAG (see [architecture.md](architecture.md))
automates this: evaluate → check degradation → retrain if needed → promote.

> The paper's controlled drift/retraining study (experiment **E6**) uses a dedicated,
> aligned pre/post protocol driven by
> [`../scripts_paper/run_shift_experiment.py`](../scripts_paper/run_shift_experiment.py), not
> this operational monitoring loop; see the [root README](../../../README.md).

## When to use which

| Goal | Path | Command |
|------|------|---------|
| Estimate a new function during development / CI | Fast | `batch-inference` / `inference-from-csv` |
| Train models for a new ISA/simulator | Slow | `run-pipeline` / `full-pipeline` |
| Keep a deployed model current on new data | Slow (incremental) | `train-incremental`, gated by `check-degradation` |

See also: [training.md](training.md) (model catalog, profiles, hyperparameters),
[serving-bentoml.md](serving-bentoml.md) (packaging/serving), and the SLIDE-x-ML
[README](../README.md).
