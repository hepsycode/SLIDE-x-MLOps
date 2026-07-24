# SLIDE-x MLOps - Complete Testing Guide

**A step-by-step guide for testing the entire ML pipeline from pre-existing CSV data to model evaluation reports.**

---

## Prerequisites

Before starting, make sure you have:

- **Docker Desktop** installed and running
- **PowerShell** terminal access (Windows)
- At least **8 GB** of RAM available
- At least **10 GB** of free disk space

**Important:** Keep Docker Desktop running throughout the entire testing process.

---

## What This Test Will Do

The `full-pipeline` command executes 6 steps automatically:

| Step | Description | Output |
|------|-------------|--------|
| 1 | Merge 4 CSV files per ISA + split by FUNCTION | train_test + ground_truth DataFrames |
| 2 | Upload train_test and ground_truth to MinIO | Timestamped folders in s3://raw/ |
| 3 | Prepare training splits (CSV -> Parquet) | train/val/test parquet in s3://splits/ |
| 4 | Train models for all targets | Best model saved to BentoML per target |
| 5 | Evaluate **ALL** models on ground truth | Per-model GT metrics + per-sample predictions |
| 6 | Generate CSV reports | 5 report types in reports/{isa}/ |

**Total time:** 30 seconds - 30 minutes (depending on profile and number of targets)

### CSV Reports Generated

For each ISA, the pipeline generates these CSV files in `repos/SLIDE-x-ML/reports/{isa}/`:

| Report | Content | Use |
|--------|---------|-----|
| `{isa}_{target}_training_results.csv` | All models trained with 16 metrics + `is_best` flag | Compare model performance (train/val) |
| `{isa}_{target}_groundtruth_all_models.csv` | **ALL models** evaluated on GT: train metrics vs GT metrics + timing | Compare ALL models on ground truth |
| `{isa}_{target}_groundtruth_predictions.csv` | Per-sample: actual vs predicted, absolute/percentage error (best model) | Analyze best model prediction quality |
| `{isa}_{target}_breakdown_BOARD.csv` | Per-BOARD metrics for ALL models on GT + train_test | Performance by board type |
| `{isa}_{target}_breakdown_FUNCTION.csv` | Per-FUNCTION metrics for ALL models on GT + train_test | Performance by function |
| `{isa}_{target}_breakdown_DATA_TYPE.csv` | Per-DATA_TYPE metrics for ALL models on GT + train_test | Performance by data type |
| `{isa}_{target}_breakdown_OPT_FLAG.csv` | Per-OPT_FLAG metrics for ALL models on GT + train_test | Performance by optimization flag |
| `{isa}_best_models_summary.csv` | Best model per target with train + GT metrics, CV, training time | Summary across all targets |
| `{isa}_pipeline_timing.csv` | Per-step timing incl. per-model GT eval: start, end, duration in seconds | Execution time statistics |

---

## Step-by-Step Testing Instructions

### Step 1: Open PowerShell and Navigate to Project

```powershell
cd c:\Users\vitto\Desktop\LAVORO-IMPORTANTE\SLIDE-x-MLOps\slide-x-mlops
```

---

### Step 2: Build and Start Services

Build the slidex-ml container (first time or after changes):

```powershell
docker-compose build slidex-ml
```

**Expected time:** 5-10 minutes (first build), 30 seconds (rebuild with cache)

Start all services:

```powershell
docker-compose up -d
```

**Expected time:** 30-60 seconds

Verify services are running:

```powershell
docker-compose ps
```

You should see `postgres`, `minio`, `redis`, `mlflow`, `slidex-ml` all with status **Up**.

---

### Step 3: Run Full Pipeline (Single Target - Quick Test)

This is the fastest test: one ISA, one target, 3 models (quick profile).

```powershell
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile quick --target clockCycles
```

**Expected time:** 20-60 seconds

**What you should see:**

```
================================================================================
SLIDE-x-ML Full Pipeline (from CSV)
================================================================================
  ISA:      leon3
  Profile:  quick
  Targets:  1 (clockCycles)
  Dataset:  /app/SLIDE-x-00-Ingestion/Collect_Raw_Data_AND_Clean/dataset
  Reports:  /app/reports
================================================================================

================================================================================
[Step 1/6] Merging CSV files and splitting by FUNCTION...
================================================================================
  Loaded Leon3-KERNEL-DECIMAL.csv: 79200 rows, 134 cols (sep=';')
  Loaded Leon3-KERNEL-INT.csv: 88000 rows, 134 cols (sep=',')
  Loaded Leon3-RECIPE-DECIMAL.csv: 73700 rows, 134 cols (sep=',')
  Loaded Leon3-RECIPE-INT.csv: 75900 rows, 134 cols (sep=',')

  Merged total: 316800 rows, 134 cols
  After dropping NaN FUNCTION: 316800 rows
  Unique FUNCTIONs: 22
  Ground truth functions: ['bfs', 'cnt', 'fac', 'insertionsort']

  Train/Test: 268400 rows (18 functions)
  Ground Truth: 48400 rows (4 functions)
  ✓ Step 1 complete

================================================================================
[Step 2/6] Uploading to MinIO...
================================================================================
  ✓ Step 2 complete

================================================================================
[Step 3/6] Preparing training splits (CSV -> Parquet)...
================================================================================
  Loaded from MinIO: 268400 rows
  Train: 160920 rows (59.9%)
  Val:   53640 rows (20.0%)
  Test:  53840 rows (20.1%)
  ✓ Step 3 complete (version: pipeline_YYYYMMDD_HHMMSS)

================================================================================
[Step 4/6] Training 1 target(s) with profile 'quick'...
================================================================================
  [1/1] Training target: clockCycles
  ----------------------------------------------------------
  Features: 130, Train samples: 160920
    linear_regression         MAE=...  R²=...
    ridge                     MAE=...  R²=...
    random_forest             MAE=...  R²=...
  ✓ Best: random_forest (MAE=...) [X.Xs]

================================================================================
[Step 5/6] Evaluating ALL models on ground truth...
================================================================================
  Using GT: leon3/.../leon3_ground_truth.csv
  GT samples: 48400
  Using train_test: leon3/.../leon3_train_test.csv
  Train/Test samples: 268400
  BOARD: GT=1 values, Train/Test=1 values
  FUNCTION: GT=4 values, Train/Test=18 values
  DATA_TYPE: GT=4 values, Train/Test=4 values
  OPT_FLAG: GT=4 values, Train/Test=4 values

  Target: clockCycles (3 models to evaluate)
    linear_regression         MAE=...         R²=...    REL=...    MAPE=...%  [0.0012s]
    ridge                     MAE=...         R²=...    REL=...    MAPE=...%  [0.0010s]
    random_forest             MAE=...         R²=...    REL=...    MAPE=...%  [0.0025s] ★
    Categorical breakdowns: 4 features, XX rows [0.05s]
  ✓ Step 5 complete: 1/1 targets evaluated on GT

================================================================================
[Step 6/6] Generating CSV reports...
================================================================================
  ✓ leon3_clockCycles_training_results.csv
  ✓ leon3_clockCycles_groundtruth_all_models.csv
  ✓ leon3_clockCycles_groundtruth_predictions.csv
  ✓ leon3_clockCycles_breakdown_BOARD.csv
  ✓ leon3_clockCycles_breakdown_FUNCTION.csv
  ✓ leon3_clockCycles_breakdown_DATA_TYPE.csv
  ✓ leon3_clockCycles_breakdown_OPT_FLAG.csv
  ✓ leon3_best_models_summary.csv
  ✓ leon3_pipeline_timing.csv

================================================================================
PIPELINE COMPLETED SUCCESSFULLY!
================================================================================
  Total time: X.Xs (X.X min)
  Reports:    /app/reports/leon3/
================================================================================
```

**Success indicators:**
- All 6 steps completed without errors
- 4 CSV reports generated in `reports/leon3/`
- Total time shown at the end

---

### Step 4: Run Full Pipeline (All Targets for ISA)

To train and evaluate **all 5 targets** for a SW ISA (text, data, bss, clockCycles, assemblyInstr):

```powershell
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile quick
```

**Expected time:** 2-5 minutes (quick profile, 5 targets x 3 models = 15 training runs + 15 GT evaluations)

This generates reports for all 5 targets:

**Per target (x5):**
- `leon3_{target}_training_results.csv` — training/validation metrics for all models
- `leon3_{target}_groundtruth_all_models.csv` — GT metrics for ALL models (train vs GT comparison)
- `leon3_{target}_groundtruth_predictions.csv` — per-sample GT predictions (best model)
- `leon3_{target}_breakdown_BOARD.csv` — per-BOARD performance breakdown (GT + train_test)
- `leon3_{target}_breakdown_FUNCTION.csv` — per-FUNCTION performance breakdown
- `leon3_{target}_breakdown_DATA_TYPE.csv` — per-DATA_TYPE performance breakdown
- `leon3_{target}_breakdown_OPT_FLAG.csv` — per-OPT_FLAG performance breakdown

**Per ISA (x1 each):**
- `leon3_best_models_summary.csv` — best model per target (train + GT metrics)
- `leon3_pipeline_timing.csv` — per-step timing incl. per-model GT eval times

---

### Step 5: Run for Other ISAs

Repeat for other ISAs as needed. Each ISA has 4 CSV files in the dataset directory.

```powershell
# ARM (5 targets: text, data, bss, clockCycles, assemblyInstr)
docker-compose exec slidex-ml slidex-ml full-pipeline arm --profile quick

# ATmega (5 targets)
docker-compose exec slidex-ml slidex-ml full-pipeline atmega --profile quick

# RISC-V (5 targets)
docker-compose exec slidex-ml slidex-ml full-pipeline riscv --profile quick

# Thumb (5 targets)
docker-compose exec slidex-ml slidex-ml full-pipeline thumb --profile quick

# Artix-7 FPGA (9 targets: DSP, BRAM, Flip_Flop, Area, min_Slack, Max_Freq, Clock_Cycles, Time, Energy)
docker-compose exec slidex-ml slidex-ml full-pipeline artix7 --profile quick
```

---

### Step 6: Check Generated Reports

Reports are saved inside the container at `/app/reports/{isa}/`, which corresponds to `repos/SLIDE-x-ML/reports/{isa}/` on your host machine (volume-mounted).

**On your host machine (PowerShell):**

```powershell
# List all generated reports
dir repos\SLIDE-x-ML\reports\ -Recurse

# View a specific report
Import-Csv repos\SLIDE-x-ML\reports\leon3\leon3_clockCycles_training_results.csv | Format-Table

# View pipeline timing
Import-Csv repos\SLIDE-x-ML\reports\leon3\leon3_pipeline_timing.csv | Format-Table
```

**Or copy files from container (if volume mount is not working):**

```powershell
docker cp slidex-ml:/app/reports ./reports-output
```

---

## Report CSV Formats

### Training Results (`{isa}_{target}_training_results.csv`)

One row per trained model, with all evaluation metrics:

| Column | Description |
|--------|-------------|
| `model` | Model type (e.g., random_forest, ridge, linear_regression) |
| `mae` | Mean Absolute Error (lower is better) |
| `rmse` | Root Mean Squared Error |
| `r2` | R-squared (0-1, higher is better) |
| `r2_pvalue` | Statistical significance of R² |
| `mape` | Mean Absolute Percentage Error (%) |
| `nrmse` | Normalized RMSE |
| `nrmspe` | Normalized RMSPE |
| `rel` | Relative accuracy (0-1, higher is better) |
| `correlation` | Pearson correlation |
| `correlation_pvalue` | Correlation p-value |
| `cv_mae_mean` | Cross-validation MAE mean |
| `cv_mae_std` | Cross-validation MAE standard deviation |
| `training_time` | Time to train this model (seconds) |
| `is_best` | True if this is the selected best model |

### Ground Truth ALL Models (`{isa}_{target}_groundtruth_all_models.csv`)

**One row per trained model**, comparing training metrics vs ground truth metrics:

| Column | Description |
|--------|-------------|
| `model` | Model type (e.g., random_forest, ridge, linear_regression) |
| `isa` | ISA identifier |
| `target` | Target metric |
| `gt_mae` | MAE on ground truth (lower is better) |
| `gt_rmse` | RMSE on ground truth |
| `gt_r2` | R² on ground truth |
| `gt_mape` | MAPE (%) on ground truth |
| `gt_rel` | REL on ground truth |
| `train_mae` | MAE on training/validation set |
| `train_rmse` | RMSE on training/validation set |
| `train_r2` | R² on training/validation set |
| `train_rel` | REL on training/validation set |
| `train_mape` | MAPE on training/validation set |
| `cv_mae_mean` | Cross-validation MAE mean |
| `cv_mae_std` | Cross-validation MAE std |
| `training_time` | Time to train this model (seconds) |
| `gt_eval_time` | Time to evaluate on GT (seconds) |
| `num_gt_samples` | Number of ground truth samples |
| `is_best` | True if this is the selected best model |

**Key use case:** Compare if the best model on train/val is also the best on ground truth. Detect overfitting by comparing `train_mae` vs `gt_mae`.

### Ground Truth Predictions (`{isa}_{target}_groundtruth_predictions.csv`)

One row per ground truth sample, with prediction details (best model only):

| Column | Description |
|--------|-------------|
| `sample_index` | Row index in ground truth dataset |
| `function` | Source function name (bfs, cnt, fac, insertionsort) |
| `actual` | True target value |
| `predicted` | Model prediction |
| `absolute_error` | \|actual - predicted\| |
| `percentage_error` | \|actual - predicted\| / actual * 100 |
| `model_type` | Best model used for prediction |
| `mae` | Aggregate MAE on ground truth |
| `rmse` | Aggregate RMSE on ground truth |
| `r2` | Aggregate R² on ground truth |
| `mape` | Aggregate MAPE on ground truth |
| `rel` | Aggregate REL on ground truth |

### Categorical Breakdown (`{isa}_{target}_breakdown_{FEATURE}.csv`)

**One file per categorical feature** (BOARD, FUNCTION, DATA_TYPE, OPT_FLAG).
Metrics computed per unique value of the feature, for ALL models, on BOTH datasets:

| Column | Description |
|--------|-------------|
| `model` | Model type (e.g., random_forest, ridge) |
| `{FEATURE}` | Category value (e.g., "Leon3", "bfs", "double", "optO1-00") or "ALL" for global |
| `dataset` | "ground_truth" or "train_test" |
| `num_samples` | Number of samples with this category value |
| `mae` | MAE on this subset |
| `rmse` | RMSE on this subset |
| `r2` | R² on this subset |
| `mape` | MAPE (%) on this subset |
| `rel` | REL on this subset |
| `is_best` | True if this is the selected best model |

**Key use cases:**
- Compare model accuracy across different FUNCTION values (e.g., "is clockCycles prediction better for `bfs` or `cnt`?")
- Check if optimization flags (OPT_FLAG) affect prediction quality
- Detect data types (DATA_TYPE) where the model struggles
- "ALL" rows give the global metrics for comparison with per-category metrics

**Example rows for `leon3_clockCycles_breakdown_FUNCTION.csv`:**

| model | FUNCTION | dataset | num_samples | mae | rmse | r2 | mape | rel | is_best |
|-------|----------|---------|-------------|-----|------|-----|------|-----|---------|
| random_forest | ALL | ground_truth | 48400 | 6303.92 | 8012.45 | 0.9963 | 10.2 | 0.95 | True |
| random_forest | bfs | ground_truth | 12100 | 5102.11 | 6455.32 | 0.9978 | 8.1 | 0.97 | True |
| random_forest | cnt | ground_truth | 12100 | 7845.23 | 9123.67 | 0.9945 | 12.5 | 0.93 | True |
| random_forest | fac | ground_truth | 12100 | 4521.87 | 5678.12 | 0.9985 | 7.3 | 0.98 | True |
| random_forest | insertionsort | ground_truth | 12100 | 7746.47 | 9792.69 | 0.9944 | 13.0 | 0.92 | True |
| random_forest | ALL | train_test | 268400 | 3201.56 | 4567.89 | 0.9988 | 5.1 | 0.98 | True |
| random_forest | astar | train_test | 14900 | 2890.34 | 3456.78 | 0.9992 | 4.2 | 0.99 | True |
| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |

### Best Models Summary (`{isa}_best_models_summary.csv`)

One row per target, summarizing the best model with both training AND GT metrics:

| Column | Description |
|--------|-------------|
| `isa` | ISA identifier |
| `target` | Target metric |
| `best_model` | Selected model type |
| `mae` | Training/validation MAE |
| `rmse` | Training/validation RMSE |
| `r2` | Training/validation R² |
| `r2_pvalue` | R² p-value |
| `rel` | Training/validation REL |
| `mape` | Training/validation MAPE (%) |
| `nrmse` | Normalized RMSE |
| `correlation` | Pearson correlation |
| `cv_mae_mean` | Cross-validation MAE mean |
| `cv_mae_std` | Cross-validation MAE std |
| `training_time` | Training time (seconds) |
| `num_models_evaluated` | Number of models compared |
| `gt_mae` | **Ground truth MAE** |
| `gt_rmse` | **Ground truth RMSE** |
| `gt_r2` | **Ground truth R²** |
| `gt_mape` | **Ground truth MAPE** |
| `gt_rel` | **Ground truth REL** |

### Pipeline Timing (`{isa}_pipeline_timing.csv`)

One row per pipeline step, with execution timing:

| Column | Description |
|--------|-------------|
| `step` | Step identifier (1, 2, 3, 4, 4.1, ..., 5, 5.clockCycles.ridge, ..., 6, total) |
| `description` | Human-readable step description |
| `start_time` | ISO timestamp of step start |
| `end_time` | ISO timestamp of step end |
| `duration_seconds` | Execution time in seconds |

**Note:** Step 4 includes sub-steps (4.1, 4.2, ...) with per-target training times.
Step 5 includes sub-steps (5.{target}.{model}) with per-model GT evaluation times.

---

## Training Profiles

Choose how many models to train per target:

| Profile | Models | Description | Estimated Time (per target) |
|---------|--------|-------------|-----------------------------|
| `quick` | 3 | linear_regression, ridge, random_forest | 5-15 seconds |
| `boosting` | 4 | gradient_boosting, xgboost, lightgbm, catboost | 10-30 seconds |
| `ensemble` | 3 | random_forest, extra_trees, bagging | 10-20 seconds |
| `linear` | 4 | linear_regression, ridge, lasso, elastic_net | 2-10 seconds |
| `all` | 8+ | All available models | 1-5 minutes |

**Example with different profiles:**

```powershell
# Fast test (3 models per target)
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile quick --target clockCycles

# Boosting models only
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile boosting --target clockCycles

# All models for thorough comparison
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile all --target clockCycles
```

---

## Complete Run Matrix: All ISAs x All Profiles

### Quick Profile (3 models per target) — Recommended for initial testing

```powershell
# SW ISAs (5 targets each: text, data, bss, clockCycles, assemblyInstr)
docker-compose exec slidex-ml slidex-ml full-pipeline arm --profile quick
docker-compose exec slidex-ml slidex-ml full-pipeline atmega --profile quick
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile quick
docker-compose exec slidex-ml slidex-ml full-pipeline riscv --profile quick
docker-compose exec slidex-ml slidex-ml full-pipeline thumb --profile quick

# HW ISA (9 targets: DSP, BRAM, Flip_Flop, Area, min_Slack, Max_Freq, Clock_Cycles, Time, Energy)
docker-compose exec slidex-ml slidex-ml full-pipeline artix7 --profile quick
```

### Boosting Profile (4 models per target)

```powershell
docker-compose exec slidex-ml slidex-ml full-pipeline arm --profile boosting
docker-compose exec slidex-ml slidex-ml full-pipeline atmega --profile boosting
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile boosting
docker-compose exec slidex-ml slidex-ml full-pipeline riscv --profile boosting
docker-compose exec slidex-ml slidex-ml full-pipeline thumb --profile boosting
docker-compose exec slidex-ml slidex-ml full-pipeline artix7 --profile boosting
```

### Ensemble Profile (3 models per target)

```powershell
docker-compose exec slidex-ml slidex-ml full-pipeline arm --profile ensemble
docker-compose exec slidex-ml slidex-ml full-pipeline atmega --profile ensemble
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile ensemble
docker-compose exec slidex-ml slidex-ml full-pipeline riscv --profile ensemble
docker-compose exec slidex-ml slidex-ml full-pipeline thumb --profile ensemble
docker-compose exec slidex-ml slidex-ml full-pipeline artix7 --profile ensemble
```

### Linear Profile (4 models per target)

```powershell
docker-compose exec slidex-ml slidex-ml full-pipeline arm --profile linear
docker-compose exec slidex-ml slidex-ml full-pipeline atmega --profile linear
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile linear
docker-compose exec slidex-ml slidex-ml full-pipeline riscv --profile linear
docker-compose exec slidex-ml slidex-ml full-pipeline thumb --profile linear
docker-compose exec slidex-ml slidex-ml full-pipeline artix7 --profile linear
```

### All Profile (8+ models per target) — Most thorough

```powershell
docker-compose exec slidex-ml slidex-ml full-pipeline arm --profile all
docker-compose exec slidex-ml slidex-ml full-pipeline atmega --profile all
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile all
docker-compose exec slidex-ml slidex-ml full-pipeline riscv --profile all
docker-compose exec slidex-ml slidex-ml full-pipeline thumb --profile all
docker-compose exec slidex-ml slidex-ml full-pipeline artix7 --profile all
```

### Single Target (per model debugging)

```powershell
# SW ISA single targets
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile quick --target text
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile quick --target data
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile quick --target bss
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile quick --target clockCycles
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile quick --target assemblyInstr

# HW ISA single targets
docker-compose exec slidex-ml slidex-ml full-pipeline artix7 --profile quick --target DSP
docker-compose exec slidex-ml slidex-ml full-pipeline artix7 --profile quick --target BRAM
docker-compose exec slidex-ml slidex-ml full-pipeline artix7 --profile quick --target Flip_Flop
docker-compose exec slidex-ml slidex-ml full-pipeline artix7 --profile quick --target Area
docker-compose exec slidex-ml slidex-ml full-pipeline artix7 --profile quick --target min_Slack
docker-compose exec slidex-ml slidex-ml full-pipeline artix7 --profile quick --target Max_Freq
docker-compose exec slidex-ml slidex-ml full-pipeline artix7 --profile quick --target Clock_Cycles
docker-compose exec slidex-ml slidex-ml full-pipeline artix7 --profile quick --target Time
docker-compose exec slidex-ml slidex-ml full-pipeline artix7 --profile quick --target Energy
```

### Expected Output Files Summary

Running all 6 ISAs with one profile generates:

| ISA | Targets | Reports per target | ISA-level reports | Total files |
|-----|---------|-------------------|-------------------|-------------|
| arm | 5 | 7 (training, gt_all, gt_pred, 4x breakdown) | 2 (best_summary, timing) | 37 |
| atmega | 5 | 7 | 2 | 37 |
| leon3 | 5 | 7 | 2 | 37 |
| riscv | 5 | 7 | 2 | 37 |
| thumb | 5 | 7 | 2 | 37 |
| artix7 | 9 | 7 | 2 | 65 |
| **Total** | **34** | | | **250 CSV files** |

---

## Optional: Model Serving (BentoML)

After running the pipeline, models are saved in BentoML. You can serve them via HTTP API.

### List Trained Models

```powershell
docker-compose exec slidex-ml bentoml models list
```

### Start Model Server

Open a **new terminal** and run:

```powershell
cd c:\Users\vitto\Desktop\LAVORO-IMPORTANTE\SLIDE-x-MLOps\slide-x-mlops
docker-compose exec slidex-ml python /app/scripts/serve_model.py leon3 clockCycles --port 3000
```

**Keep this terminal open.** The server runs on port 3000 inside the container.

### Test Endpoints

In another terminal (all endpoints use **POST** - BentoML 1.4 requirement):

```powershell
# Health check
docker-compose exec slidex-ml curl -s -X POST http://localhost:3000/health

# Model info (metrics, hyperparameters, features)
docker-compose exec slidex-ml curl -s -X POST http://localhost:3000/info

# Single prediction
docker-compose exec slidex-ml curl -s -X POST http://localhost:3000/predict -H "Content-Type: application/json" -d "{\"features\": [1.0, 2.0, 3.0]}"
```

**Note:** Adjust the features list to match the model's expected number of features (check `num_features` from the `/info` endpoint).

### Swagger UI

Open http://localhost:3000 in your browser to see the auto-generated BentoML API documentation.

---

## Optional: MLflow UI

View experiment tracking data:

1. Open http://localhost:5000 in your browser
2. Click on "slidex-ml" experiment
3. Find runs for your ISA/target
4. Check **Metrics** tab: mae, rmse, r2, rel, p-values
5. Check **Parameters** tab: hyperparameters (hp_n_estimators, hp_max_depth, etc.)

---

## Optional: MinIO Console

View uploaded datasets:

1. Open http://localhost:9001 in your browser
2. Login: `minioadmin` / `minioadmin`
3. Browse buckets:
   - **raw/**: train_test and ground_truth CSVs (timestamped folders)
   - **splits/**: train/val/test parquet files

---

## Complete Command Reference

### Full Pipeline

```powershell
# Single target (quick test)
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile quick --target clockCycles

# All targets for ISA
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile quick

# All targets with thorough training
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile all

# Custom dataset directory and reports directory
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile quick --dataset-dir /app/custom/data --reports-dir /app/custom/reports

# Custom train/val/test split sizes
docker-compose exec slidex-ml slidex-ml full-pipeline leon3 --profile quick --test-size 0.15 --val-size 0.15
```

### PowerShell Wrapper (commands.ps1)

```powershell
.\commands.ps1 slidex-ml-full-pipeline -ISA leon3 -TRAIN_PROFILE quick -TARGET_METRIC clockCycles
```

### Service Management

```powershell
docker-compose up -d              # Start all services
docker-compose ps                 # Check status
docker-compose logs slidex-ml     # View logs
docker-compose logs -f slidex-ml  # Follow logs
docker-compose down               # Stop all services
docker-compose down -v            # Stop and delete all data (WARNING!)
```

---

## Available ISAs and Their CSV Files

| ISA | Identifier | CSV Prefix | # Targets |
|-----|------------|------------|-----------|
| ARM | `arm` | `Arm` | 5 (text, data, bss, clockCycles, assemblyInstr) |
| ATmega | `atmega` | `Atmega328p` | 5 |
| Leon3 | `leon3` | `Leon3` | 5 |
| RISC-V | `riscv` | `RiscV` | 5 |
| Thumb | `thumb` | `Thumb` | 5 |
| Artix-7 | `artix7` | `xc7a100t-1csg324-Artix-7-200-MHz` | 9 (DSP, BRAM, Flip_Flop, Area, min_Slack, Max_Freq, Clock_Cycles, Time, Energy) |

Each ISA has 4 CSV files in `repos/SLIDE-x-ML/SLIDE-x-00-Ingestion/Collect_Raw_Data_AND_Clean/dataset/`:
- `{Prefix}-KERNEL-DECIMAL.csv` (semicolon-separated)
- `{Prefix}-KERNEL-INT.csv` (comma-separated)
- `{Prefix}-RECIPE-DECIMAL.csv` (comma-separated)
- `{Prefix}-RECIPE-INT.csv` (comma-separated)

**Note:** The pipeline auto-detects the CSV delimiter (`;` or `,`).

---

## Ground Truth Split

The FUNCTION column determines the data split:

- **Ground Truth (4 functions):** bfs, cnt, fac, insertionsort
- **Train/Test (remaining functions):** All other functions in the dataset

This is a deterministic split (not random), ensuring reproducible evaluation across runs.

---

## Timing Data for Statistics

The `{isa}_pipeline_timing.csv` file records execution times for every step of the pipeline.

**Example content:**

| step | description | start_time | end_time | duration_seconds |
|------|-------------|------------|----------|-----------------|
| 1 | Merge CSV & FUNCTION-based split | 2026-02-10T14:30:00 | 2026-02-10T14:30:05 | 5.23 |
| 2 | Upload to MinIO | 2026-02-10T14:30:05 | 2026-02-10T14:30:08 | 2.87 |
| 3 | Prepare training splits (train/val/test parquet) | 2026-02-10T14:30:08 | 2026-02-10T14:30:12 | 4.15 |
| 4 | Train 5 targets (profile: quick) | 2026-02-10T14:30:12 | 2026-02-10T14:30:42 | 29.63 |
| 4.1 | Train text (3 models) | 2026-02-10T14:30:12 | 2026-02-10T14:30:18 | 5.92 |
| 4.2 | Train data (3 models) | 2026-02-10T14:30:18 | 2026-02-10T14:30:24 | 5.41 |
| 4.3 | Train bss (3 models) | 2026-02-10T14:30:24 | 2026-02-10T14:30:29 | 5.18 |
| 4.4 | Train clockCycles (3 models) | 2026-02-10T14:30:29 | 2026-02-10T14:30:35 | 6.33 |
| 4.5 | Train assemblyInstr (3 models) | 2026-02-10T14:30:35 | 2026-02-10T14:30:42 | 6.79 |
| 5 | Ground truth evaluation | 2026-02-10T14:30:42 | 2026-02-10T14:30:45 | 2.54 |
| 6 | Generate CSV reports | 2026-02-10T14:30:45 | 2026-02-10T14:30:45 | 0.12 |
| total | Total pipeline execution | 2026-02-10T14:30:00 | 2026-02-10T14:30:45 | 44.54 |

**Use cases for timing data:**
- Compare execution times across ISAs
- Compare execution times across training profiles (quick vs all)
- Identify bottleneck steps (training usually dominates)
- Track per-target training times (steps 4.1, 4.2, ...)
- Estimate total pipeline cost for all 6 ISAs

**Load timing data in Python:**

```python
import pandas as pd

timing = pd.read_csv("repos/SLIDE-x-ML/reports/leon3/leon3_pipeline_timing.csv")

# Total pipeline time
total = timing[timing["step"] == "total"]["duration_seconds"].values[0]
print(f"Total: {total:.1f}s")

# Per-step breakdown
steps = timing[~timing["step"].str.contains(r"\.", regex=True)]
print(steps[["step", "description", "duration_seconds"]])

# Per-target training times
target_steps = timing[timing["step"].str.startswith("4.")]
print(target_steps[["description", "duration_seconds"]])
```

---

## Troubleshooting

### Docker Desktop not running

```
error during connect: This error may indicate that the docker daemon is not running
```

**Solution:** Start Docker Desktop and wait until it's fully ready, then retry.

### Service not running

```
service "slidex-ml" is not running
```

**Solution:** `docker-compose up -d` to start all services.

### MLflow warnings during training

```
MLflow logging failed (continuing anyway): API request to endpoint .../logged-models failed...
```

**This is NORMAL.** Training continues and models are saved to BentoML. MLflow model registry is optional.

### CSV file not found

```
FileNotFoundError: CSV file not found: /app/SLIDE-x-00-Ingestion/.../Leon3-KERNEL-DECIMAL.csv
```

**Solution:** Verify CSV files exist in the dataset directory:
```powershell
docker-compose exec slidex-ml ls /app/SLIDE-x-00-Ingestion/Collect_Raw_Data_AND_Clean/dataset/
```

### "Method Not Allowed" when testing BentoML endpoints

BentoML 1.4 uses **POST** for all endpoints. Use `-X POST`:
```powershell
docker-compose exec slidex-ml curl -s -X POST http://localhost:3000/health
```

### Port already in use

```powershell
# Try a different port
docker-compose exec slidex-ml python /app/scripts/serve_model.py leon3 clockCycles --port 3001
```

---

## Test Summary Checklist

- [ ] **Step 2:** Docker services started (all show "Up")
- [ ] **Step 3:** Single target pipeline completed (1 target, quick profile)
- [ ] **Step 4:** All targets pipeline completed (5 targets for SW ISA, quick profile)
- [ ] **Step 6:** CSV reports exist in `repos/SLIDE-x-ML/reports/{isa}/`
  - [ ] `{isa}_{target}_training_results.csv` (one per target)
  - [ ] `{isa}_{target}_groundtruth_predictions.csv` (one per target)
  - [ ] `{isa}_best_models_summary.csv`
  - [ ] `{isa}_pipeline_timing.csv`
- [ ] **Optional:** BentoML serving endpoints respond correctly
- [ ] **Optional:** MLflow UI shows experiments and metrics

**If all required items are checked, the system is working correctly!**

---

## Cleanup (After Testing)

```powershell
# Stop all services
docker-compose down

# Remove all data (WARNING: deletes trained models and uploaded data)
docker-compose down -v
```

---

**Last Updated:** February 10, 2026
**Version:** 2.0.0
**Tested on:** Leon3 ISA, clockCycles target, quick profile
**Architecture:** full-pipeline CLI command with 6-step orchestration
