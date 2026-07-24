# SLIDE-x MLOps

Production-grade MLOps orchestration framework for **SLIDE-x** (System-Level Infrastructure for HW/SW Dataset Extraction).

End-to-end pipeline: SLIDE-x simulation &rarr; data collection &rarr; cleaning &rarr; feature engineering &rarr; feature selection / pruning / PCA &rarr; AutoML training (35+ models) &rarr; evaluation &rarr; model registry &rarr; inference serving.

**Single-target architecture**: each model is trained for exactly one ISA and one target metric. Model naming follows the convention `slidex-{isa}-{target}` (e.g., `slidex-arm-clockCycles`, `slidex-artix7-Energy`). SW and HW ISAs use different feature sets and different target lists.

---

## Architecture

```
                        +-------------+
                        |   FastAPI   | :8000
                        |   (REST)    |
                        +------+------+
                               |
    +--------------------------+--------------------------+
    |              |           |           |              |
+---v---+  +------v------+ +--v---+ +----v----+  +------v------+
| MinIO |  | PostgreSQL  | |Redis | | MLflow  |  |  Airflow    |
| :9000 |  |   :5432     | |:6379 | | :5000   |  |  :8081      |
+---+---+  +------+------+ +--+---+ +----+----+  +------+------+
    |             |            |          |              |
    | raw/        | slidex DB  | cache    | tracking     | 5 DAGs
    | cleaned/    | - splits   | features | registry     | - ingestion
    | features/   | - features | predict  | artifacts    | - features
    | artifacts   | - runs     |          |              | - training
    |             | - drift    |          |              | - evaluation
    +-------------+------------+----------+--------------+ - full pipeline
```

### Single-Target Model Design

Every trained model maps to exactly one `(ISA, target)` pair. There is no multi-output regression; each target metric gets its own independent model registered in MLflow under the name `slidex-{isa}-{target}`.

For a SW ISA like ARM with 5 targets, a full training run produces 5 separate models:

```
slidex-arm-text
slidex-arm-data
slidex-arm-bss
slidex-arm-clockCycles
slidex-arm-assemblyInstr
```

For the HW ISA (Artix-7) with 9 targets, it produces 9 separate models:

```
slidex-artix7-DSP
slidex-artix7-BRAM
slidex-artix7-Flip_Flop
slidex-artix7-Area
slidex-artix7-min_Slack
slidex-artix7-Max_Freq
slidex-artix7-Clock_Cycles
slidex-artix7-Time
slidex-artix7-Energy
```

---

## Quick Start

### Prerequisites

- Docker & Docker Compose
- 8 GB RAM minimum (16 GB recommended)

### 1. Clone and prepare repositories

```bash
git clone <this-repo> slidex-mlops
cd slidex-mlops

# Place upstream SLIDE-x projects in repos/
mkdir -p repos
git clone https://github.com/hepsycode/SLIDE-x.git repos/SLIDE-x
git clone https://github.com/hepsycode/SLIDE-x-ML-ESL.git repos/SLIDE-x-ML
```

### 2. Start all services

```bash
make build
make up
```

### 3. Verify services are running

```bash
make health
make urls
```

### 4. Run the SLIDE-x simulation (data collection)

```bash
make simulate
```

This launches the `hepsycode/slide-x:1.0` container, runs the HW/SW simulator, and saves raw CSV results to `data/raw/`.

### 5. Run the ML pipeline

```bash
# Full pipeline for a single target: ingest -> clean -> features -> train -> evaluate
make slidex-ml-pipeline ISA=arm TARGET=clockCycles

# Train ALL targets for an ISA at once
make slidex-ml CMD="train-all arm"

# Or step by step for a single target
make slidex-ml CMD="ingest /app/data/raw --isa arm"
make slidex-ml CMD="clean arm"
make slidex-ml CMD="engineer arm"
make slidex-ml CMD="split arm"
make slidex-ml CMD="train arm --target clockCycles"
make slidex-ml CMD="evaluate arm --target clockCycles"

# Evaluate all targets for an ISA
make slidex-ml CMD="evaluate-all arm"

# List available targets for an ISA
make slidex-ml CMD="list-targets arm"
```

---

## Service URLs

| Service | URL | Credentials |
|---------|-----|-------------|
| FastAPI (REST) | http://localhost:8000/docs | - |
| Airflow | http://localhost:8081 | airflow / airflow |
| MLflow | http://localhost:5000 | - |
| MinIO Console | http://localhost:9001 | minioadmin / minioadmin |
| Feast | http://localhost:6566 | - |
| Redis | localhost:6379 | - |

---

## Project Structure

```
slidex-mlops/
|-- docker/                         # Dockerfiles
|   |-- airflow/
|   |-- api/
|   |-- mlflow/
|   |-- serving/
|   +-- worker/
|-- src/
|   |-- slidex/                     # Core orchestration library
|   |   |-- config/                 # Pydantic settings
|   |   |-- data/                   # Data loaders (MinIO, PostgreSQL)
|   |   |-- features/              # Feast integration
|   |   |-- models/                # Model trainers + registry
|   |   |-- monitoring/            # Drift + quality (Evidently)
|   |   |-- serving/               # Inference service
|   |   +-- cli/                   # Typer CLI (slidex)
|   +-- api/                       # FastAPI application
|       +-- routes/                # REST endpoints
|-- orchestration/airflow/dags/    # Airflow DAGs
|-- infrastructure/                # Service configs
|   |-- postgres/init/             # SQL schema init scripts
|   |-- minio/policies/
|   +-- redis/
|-- repos/                         # Upstream projects (DO NOT MODIFY)
|   |-- SLIDE-x/                   # HW/SW simulation framework
|   +-- SLIDE-x-ML/                # ML pipeline services
|       |-- config/                # Pydantic settings + data contract
|       |-- services/              # Python service implementations
|       |   |-- ingestion/         # CSV parsing, ISA detection
|       |   |-- validation/        # Data quality, cleaning
|       |   |-- feature_engineering/ # Derived features, selection, PCA
|       |   |-- training/          # AutoML trainer (35+ models)
|       |   |-- evaluation/        # Model evaluation, GT comparison
|       |   +-- inference/         # Prediction serving, Redis cache
|       |-- feature_store/         # Feast definitions
|       |-- dags/                  # Airflow DAGs
|       +-- cli/                   # Typer CLI (slidex-ml)
|-- docker-compose.yml
|-- pyproject.toml
+-- Makefile
```

---

## Pipeline Stages

### Stage 1: Data Collection (SLIDE-x Simulation)

The `hepsycode/slide-x:1.0` Docker container runs cycle-accurate HW/SW simulations across 6 ISA architectures. Raw results are saved as CSV files.

```bash
make simulate
```

### Stage 2: Data Ingestion

Parse raw CSV files, detect ISA type from filenames, convert to Parquet, and upload to MinIO.

```bash
slidex-ml ingest /data/raw --isa arm
```

### Stage 3: Data Cleaning & Validation

Normalize column names, handle missing values, remove duplicates, coerce types, and optionally remove outliers. Data quality checks validate schema, completeness, and value ranges.

```bash
slidex-ml clean arm
slidex-ml validate arm
```

### Stage 4: Feature Engineering

Compute derived features from raw metrics. SW ISAs and HW ISAs use **different feature sets** reflecting their distinct input characteristics.

**SW features** (ARM, Atmega, Leon3, RISC-V, Thumb):
- Halstead-derived metrics (volume, difficulty, effort ratios)
- Complexity ratios (cyclomatic density, decision density)
- Operator aggregations (arithmetic, comparison, logical, bitwise)
- Control flow features (loops, conditionals, nesting complexity)
- Type declaration features (int/float ratios, pointer/array ratios)

**HW features** (Artix-7):
- Synthesis-derived metrics (resource utilization ratios)
- Timing characteristics (slack, frequency, critical path)
- Area decomposition (LUT, FF, BRAM, DSP breakdowns)
- Power/energy metrics

```bash
slidex-ml engineer arm
```

### Stage 5: Feature Selection, Pruning & PCA

Multiple selection strategies:
- **Correlation-based** ranking
- **Random Forest** importance
- **Mutual Information** scoring
- **Combined** (weighted ensemble of all three)
- **Pruning**: remove features with correlation > 0.95
- **PCA**: reduce dimensionality preserving 95% variance

```bash
slidex-ml split arm
```

### Stage 6: Model Training (AutoML) -- Single Target

Train and compare **35+ regression models** across 12 categories for a **single target at a time**, all tracked in MLflow. Each trained model is registered as `slidex-{isa}-{target}`.

| Category | Models |
|----------|--------|
| Linear | Linear Regression, Ridge, Lasso, ElasticNet, Bayesian Ridge, LARS, Huber, Quantile, Theil-Sen, RANSAC, Passive Aggressive, SGD, Polynomial |
| SVM | SVR (RBF), Linear SVR, Nu-SVR |
| Neighbors | KNN, Radius Neighbors |
| Trees | Decision Tree, Extra Tree |
| Bagging | Random Forest, Extra Trees, Bagging |
| Boosting | Gradient Boosting, AdaBoost, HistGradientBoosting, XGBoost, LightGBM, CatBoost |
| Stacking | Stacking Regressor, Voting Regressor |
| Gaussian Process | GPR |
| Neural Network | MLP Regressor |
| GLM | Gamma, Poisson, Tweedie |
| Bayesian | ARD Regression |
| Kernel | Kernel Ridge |

```bash
# Train all 35+ models for a single target
slidex-ml train arm --target clockCycles

# Train a specific model category for a single target
slidex-ml train arm --target clockCycles --model xgboost

# Train ALL targets for an ISA (iterates over every target)
slidex-ml train-all arm
```

### Stage 7: Evaluation & Model Registry

Evaluate models on held-out test data and ground truth. Compare against production baselines. Promote best model. Each model is evaluated independently per target.

```bash
# Evaluate a single target
slidex-ml evaluate arm --target clockCycles

# Evaluate ALL targets for an ISA
slidex-ml evaluate-all arm

# Promote best model for a specific target
slidex-ml promote arm 1 --stage Production
```

### Stage 8: Inference Serving

Serve predictions via REST API with Redis caching. Specify the ISA and target to load the correct `slidex-{isa}-{target}` model.

```bash
slidex-ml predict arm --target clockCycles /path/to/features.csv
```

---

## ISA Support

| ISA | Type | Targets |
|-----|------|---------|
| ARM | SW | text, data, bss, clockCycles, assemblyInstr |
| Atmega | SW | text, data, bss, clockCycles, assemblyInstr |
| Leon3 | SW | text, data, bss, clockCycles, assemblyInstr |
| RiscV | SW | text, data, bss, clockCycles, assemblyInstr |
| Thumb | SW | text, data, bss, clockCycles, assemblyInstr |
| Artix-7 | HW | DSP, BRAM, Flip_Flop, Area, min_Slack, Max_Freq, Clock_Cycles, Time, Energy |

**Total models for full coverage**: 5 SW ISAs x 5 targets + 1 HW ISA x 9 targets = **34 models**.

## Target Metrics

### Software Targets (ARM, Atmega, Leon3, RISC-V, Thumb) -- 5 targets per ISA

| Target | Column | Description |
|--------|--------|-------------|
| text | `text` | Code segment size |
| data | `data` | Data segment size |
| bss | `bss` | BSS segment size |
| Clock Cycles | `clockCycles` | Execution clock cycles |
| Assembly Instructions | `assemblyInstr` | Number of assembly instructions |

### Hardware Targets (Artix-7 only) -- 9 targets

| Target | Column | Description |
|--------|--------|-------------|
| DSP | `DSP` | DSP block utilization |
| BRAM | `BRAM` | Block RAM utilization |
| Flip-Flop | `Flip_Flop` | Flip-flop utilization |
| Area | `Area` | Total area (LUTs) |
| Min Slack | `min_Slack` | Minimum timing slack |
| Max Frequency | `Max_Freq` | Maximum operating frequency |
| Clock Cycles | `Clock_Cycles` | HW execution cycles |
| Time | `Time` | Execution time |
| Energy | `Energy` | Energy consumption |

---

## Airflow DAGs

| DAG | Schedule | Description |
|-----|----------|-------------|
| `slidex_ingestion` | Manual | CSV ingestion + validation + cleaning |
| `slidex_feature_engineering` | Manual | Feature computation + selection + splitting |
| `slidex_training` | Manual | AutoML training + model comparison + registration (single target) |
| `slidex_evaluation` | Weekly | Model evaluation + regression detection + GT comparison |
| `slidex_full_pipeline` | Manual | Orchestrates all DAGs end-to-end |

---

## Make Commands

```bash
# Infrastructure
make build              # Build all Docker images
make up                 # Start all services
make down               # Stop all services
make restart            # Restart all services
make logs               # Show service logs
make clean              # Remove volumes and containers
make health             # Check service health
make urls               # Show service URLs

# Development
make dev                # Start only infrastructure services
make test               # Run tests
make lint               # Run linters
make db-shell           # Open PostgreSQL shell

# SLIDE-x Simulation
make simulate           # Run SLIDE-x simulator container

# SLIDE-x-ML Pipeline (single target)
make slidex-ml CMD="train arm --target clockCycles"    # Train single target
make slidex-ml CMD="train-all arm"                     # Train ALL targets for ISA
make slidex-ml CMD="evaluate arm --target clockCycles" # Evaluate single target
make slidex-ml CMD="evaluate-all arm"                  # Evaluate ALL targets for ISA
make slidex-ml CMD="list-targets arm"                  # List available targets for ISA

# SLIDE-x-ML Pipeline (shortcuts)
make slidex-ml-ingest ISA=arm                          # Ingest data
make slidex-ml-train ISA=arm TARGET=clockCycles        # Train models for one target
make slidex-ml-evaluate ISA=arm TARGET=clockCycles     # Evaluate one target
make slidex-ml-pipeline ISA=arm TARGET=clockCycles     # Full pipeline for one target
make slidex-ml-list                                    # List registered models

# Core CLI
make cli CMD="..."      # Run slidex CLI
make train ISA=arm      # Train via core CLI
make promote ISA=arm    # Promote model
make pipeline ISA=arm   # Run core pipeline
```

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/data/splits` | GET | List available data splits |
| `/api/v1/features/registry` | GET | List registered features |
| `/api/v1/models/list` | GET | List all registered models |
| `/api/v1/models/{isa}/production` | GET | Get production model for ISA |
| `/api/v1/predict/single` | POST | Single-sample prediction (requires ISA + target) |
| `/api/v1/predict/batch` | POST | Batch predictions (requires ISA + target) |
| `/api/v1/monitoring/drift/history` | GET | Drift detection history |

---

## Tech Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| API | FastAPI | 0.111 |
| Orchestration | Apache Airflow | 2.9.3 |
| Experiment Tracking | MLflow | 2.15.1 |
| Feature Store | Feast + Redis | 0.39.1 |
| Monitoring | Evidently | 0.4.30 |
| Object Storage | MinIO (S3) | latest |
| Database | PostgreSQL | 16 |
| Cache | Redis | 7 |
| ML | scikit-learn, XGBoost, LightGBM, CatBoost | latest |
| Runtime | Python 3.11, Docker | - |

---

## Configuration

All configuration is managed via environment variables and Pydantic settings. Copy `.env.example` to `.env` and adjust values as needed.

Key environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `MINIO_ENDPOINT` | `minio:9000` | MinIO endpoint |
| `POSTGRES_HOST` | `postgres` | PostgreSQL host |
| `REDIS_HOST` | `redis` | Redis host |
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` | MLflow URI |
| `TRAINING_CV_FOLDS` | `5` | Cross-validation folds |
| `TRAINING_TEST_SIZE` | `0.15` | Test set proportion |

---

## License

GNU General Public License v3.0 - see [LICENSE](LICENSE) for details.
