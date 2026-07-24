# Data preparation

How to produce the ML-ready dataset from a **fresh SLIDE-x simulation**, i.e. the slow-path
data-generation flow: run the simulator, aggregate the scattered outputs, split into
train/test vs ground truth, and upload to MinIO.

> **Reproducing the paper (E1) does not require this flow.** The paper's per-ISA
> `slidex-ml full-pipeline <isa>` reads the **pre-merged** raw CSVs already provided under
> [`../SLIDE-x-00-Ingestion/Collect_Raw_Data_AND_Clean/dataset/`](../SLIDE-x-00-Ingestion/Collect_Raw_Data_AND_Clean/dataset/)
> and performs the leakage-aware **`FUNCTION`-based** split internally (see
> [data-contract.md](data-contract.md) and the [root README](../../../README.md)). Use the
> flow below only to regenerate the dataset from a new simulation.

## Pipeline overview

```
1. SIMULATION (manual)  → designers run launch.sh   → scattered data in SLIDE-x-AGGR
2. AGGREGATION          → notebook pipeline          → TotalParameterMatrix.csv
3. SPLIT + UPLOAD       → train_test + ground_truth  → s3://raw/<isa>/
4. ML PIPELINE          → feature eng. → training    → registered models
```

Simulation is **manual**: designers must run it before aggregation.

## Step 1 — Simulation (manual)

```bash
docker compose --profile pipeline run --rm --entrypoint bash slidex-ingestion
# inside the container:
cd /SLIDE-x && bash launch.sh && exit
```

Output: scattered CSVs under `/SLIDE-x/SLIDE-x-AGGR/<isa>/`.

## Step 2 — Aggregation + upload (automatic)

```bash
docker-compose exec slidex-ml slidex-ml aggregate arm
```

This executes the aggregation notebooks in
`SLIDE-x-00-Ingestion/Collect_Raw_Data_AND_Clean/` (via papermill) to build
`dataset/TotalParameterMatrix.csv`, splits it into train/test and ground truth, and uploads:

```
s3://raw/arm/arm_train_test.csv
s3://raw/arm/arm_ground_truth.csv
```

## Step 3 — Verify in MinIO

- **Console:** http://localhost:9001 (`minioadmin` / `minioadmin`) → bucket `raw` → `arm/`.
- **CLI:**

  ```bash
  docker-compose exec slidex-ml python - <<'EOF'
  from minio import Minio
  c = Minio("minio:9000", access_key="minioadmin", secret_key="minioadmin", secure=False)
  for o in c.list_objects("raw", prefix="arm/", recursive=True):
      print(o.object_name, o.size)
  EOF
  ```

## Step 4 — Continue the pipeline

```bash
docker-compose exec slidex-ml slidex-ml engineer arm                         # feature engineering
docker-compose exec slidex-ml slidex-ml train arm --target clockCycles       # training
docker-compose exec slidex-ml slidex-ml list-bentoml-models --isa arm        # verify packaged model
```

## Configuration

- **Aggregation split ratio** (train_test vs ground truth) and **notebook timeout**:
  `services/aggregation/notebook_aggregator.py` (`split_train_test_gt(..., gt_ratio=0.2)`,
  `subprocess.run(..., timeout=1800)`).

> Note: this aggregation-time split is distinct from (a) the pipeline's 60/20/20
> train/val/test split on the non-GT pool and (b) the paper's `FUNCTION`-based GT split used
> by `full-pipeline`. For the paper's protocol, use `full-pipeline` — see
> [data-contract.md](data-contract.md).

## Troubleshooting

| Symptom | Check |
|---------|-------|
| Simulation fails | `docker compose --profile pipeline run --rm --entrypoint bash slidex-ingestion`, then `ls -l /SLIDE-x/launch.sh` and run it manually; inspect `/SLIDE-x/SLIDE-x-AGGR/`. |
| Aggregation fails | Simulation data present? `docker exec slidex-ingestion ls -lh /SLIDE-x/SLIDE-x-AGGR/`; papermill installed? `papermill --version`; run a notebook manually to see the error. |
| Data not in MinIO | `TotalParameterMatrix.csv` exists in `.../dataset/`? MinIO reachable? `docker-compose exec slidex-ml python -c "from minio import Minio; print('ok')"`. |
| Notebook stalls | `docker-compose logs -f slidex-ml`; raise the timeout in `notebook_aggregator.py`. |

See also: [training.md](training.md), [inference.md](inference.md), and the SLIDE-x-ML
[README](../README.md).
