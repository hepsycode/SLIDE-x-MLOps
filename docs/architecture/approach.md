# SLIDE-x MLOps - Technical Approach & Architecture

**Version**: 0.3.0
**Last Updated**: February 2026
**Audience**: Everyone - from beginners to experts

---

## Table of Contents

1. [What is This Project?](#1-what-is-this-project)
2. [Core Concept: Single-Target Architecture](#2-core-concept-single-target-architecture)
3. [System Architecture](#3-system-architecture)
4. [Data Flow & Storage](#4-data-flow--storage)
5. [The Complete MLOps Pipeline](#5-the-complete-mlops-pipeline)
6. [Supported Hardware Architectures](#6-supported-hardware-architectures-isas)
7. [Machine Learning Models](#7-machine-learning-models)
8. [Airflow Orchestration](#8-airflow-orchestration)
9. [Using the System](#9-using-the-system)
10. [Services & Components](#10-services--components)

---

## 1. What is This Project?

### The Problem We're Solving

Imagine you're designing a computer chip or an embedded system (like the computer inside your microwave or car). Before manufacturing it, you want to know:
- How fast will it run?
- How much memory will it use?
- How much power will it consume?
- How much physical space will the circuits take?

Traditionally, you'd have to build a prototype and test it - **expensive and slow**. What if we could **predict** these metrics using Machine Learning, just by analyzing the software code?

### What is SLIDE-x?

**SLIDE-x** (System-Level Infrastructure for HW/SW Dataset Extraction) is a simulator that:
1. Takes embedded C code as input
2. Runs detailed hardware/software simulations
3. Produces measurements (clock cycles, memory usage, power consumption, etc.)
4. Saves these measurements in CSV files

Think of it like a **virtual lab** where you can test your embedded systems without building physical hardware.

### What is This MLOps Platform?

This platform takes the data from SLIDE-x and automates the process of:
1. **Collecting** the simulation data
2. **Cleaning** and preparing it
3. **Training** machine learning models to predict performance
4. **Evaluating** model accuracy
5. **Deploying** the best models for real-world use
6. **Monitoring** model performance over time

**MLOps** = Machine Learning + Operations (like DevOps, but for ML)

### Why Do We Need This?

**Without this platform**: A data scientist manually runs simulations, writes custom scripts, trains models in Jupyter notebooks, copy-pastes results - **error-prone, not repeatable, not scalable**.

**With this platform**: Everything is automated, version-controlled, monitored, and production-ready. Train 35+ models with one command. Deploy models that can predict embedded system performance in milliseconds.

---

## 2. Core Concept: Single-Target Architecture

### What Does "Single-Target" Mean?

**Simple Explanation**: Each machine learning model predicts exactly **ONE thing** for **ONE type of processor**.

**Example**:
- Model A predicts "clock cycles" for ARM processors
- Model B predicts "memory usage" for ARM processors
- Model C predicts "clock cycles" for RISC-V processors

We **DO NOT** create one model that predicts multiple things at once. Each model is a specialist.

### Why Single-Target?

**Analogy**: Imagine hiring experts vs generalists.
- A heart surgeon (specialist) is better at heart surgery than a general doctor
- A divorce lawyer (specialist) is better at divorce cases than a general lawyer

Similarly:
- A model trained **only** to predict clock cycles learns patterns specific to timing
- A model trained to predict **both** clock cycles and memory would try to learn patterns for both, potentially being worse at each

### Model Naming Convention

Every model follows this pattern: `slidex-{processor}-{metric}`

**Examples**:
- `slidex-arm-clockCycles` - Predicts clock cycles for ARM processors
- `slidex-arm-text` - Predicts code size for ARM processors
- `slidex-artix7-Energy` - Predicts energy consumption for Artix-7 FPGA

### How Many Models in Total?

We have **6 processor types** (ISAs - Instruction Set Architectures):

**Software Processors** (5 types):
- ARM, Atmega, Leon3, RISC-V, Thumb
- Each has **5 metrics to predict**: text, data, bss, clockCycles, assemblyInstr
- **5 processors × 5 metrics = 25 models**

**Hardware Processor** (1 type):
- Artix-7 FPGA
- Has **9 metrics to predict**: DSP, BRAM, Flip_Flop, Area, min_Slack, Max_Freq, Clock_Cycles, Time, Energy
- **1 processor × 9 metrics = 9 models**

**TOTAL: 34 single-target models**

### Visual Example

```
ARM Processor Models (5 models):
├── slidex-arm-text           (predicts code size)
├── slidex-arm-data           (predicts data size)
├── slidex-arm-bss            (predicts BSS size)
├── slidex-arm-clockCycles    (predicts execution time)
└── slidex-arm-assemblyInstr  (predicts instruction count)

Artix-7 FPGA Models (9 models):
├── slidex-artix7-DSP         (predicts DSP block usage)
├── slidex-artix7-BRAM        (predicts memory block usage)
├── slidex-artix7-Flip_Flop   (predicts flip-flop usage)
├── slidex-artix7-Area        (predicts total area)
├── slidex-artix7-min_Slack   (predicts timing slack)
├── slidex-artix7-Max_Freq    (predicts max frequency)
├── slidex-artix7-Clock_Cycles(predicts execution cycles)
├── slidex-artix7-Time        (predicts execution time)
└── slidex-artix7-Energy      (predicts energy consumption)
```

---

## 3. System Architecture

### The Big Picture

Think of the system as a **factory with specialized departments**:

```
                    ┌─────────────────────┐
                    │   User Interface    │
                    │  (CLI / Web API)    │
                    └──────────┬──────────┘
                               │
              ┌────────────────┼────────────────┐
              ▼                ▼                ▼
      ┌──────────┐      ┌──────────┐    ┌──────────┐
      │ Airflow  │      │ FastAPI  │    │   CLI    │
      │ (Boss)   │      │ (Server) │    │(Commands)│
      └─────┬────┘      └────┬─────┘    └────┬─────┘
            │                │               │
            └────────────────┼───────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                    ▼
┌──────────────┐     ┌──────────────┐    ┌──────────────┐
│    MinIO     │     │  PostgreSQL  │    │    Redis     │
│ (File Room)  │     │  (Database)  │    │ (Quick Notes)│
└──────┬───────┘     └──────┬───────┘    └──────┬───────┘
       │                    │                    │
       └────────────────────┼────────────────────┘
                            │
       ┌────────────────────┼────────────────┐
       ▼                    ▼                ▼
┌────────────┐      ┌────────────┐   ┌────────────┐
│   MLflow   │      │   Feast    │   │  SLIDE-x   │
│ (Registry) │      │  (Store)   │   │ (Simulator)│
└────────────┘      └────────────┘   └────────────┘
```

### Component Descriptions (In Simple Terms)

#### 1. **SLIDE-x Simulator**
- **What it does**: Runs embedded system simulations
- **Input**: C code for embedded systems
- **Output**: CSV files with performance measurements
- **Analogy**: Like a flight simulator, but for computer chips

#### 2. **MinIO (Object Storage)**
- **What it does**: Stores large files (like a file cabinet)
- **Why we use it**: Better than a regular file system for large-scale data
- **What's stored**: Raw data, cleaned data, processed features, model artifacts
- **Analogy**: Like Dropbox or Google Drive, but for our data pipeline

#### 3. **PostgreSQL (Database)**
- **What it does**: Stores structured information in tables
- **Why we use it**: Fast lookups, relationships between data
- **What's stored**: Metadata (info about data), model versions, experiment history
- **Analogy**: Like an Excel spreadsheet on steroids

#### 4. **Redis (Cache)**
- **What it does**: Stores temporary data for super-fast access
- **Why we use it**: Speed! Answers questions in microseconds
- **What's stored**: Recently used features, prediction results
- **Analogy**: Like sticky notes on your desk for quick reference

#### 5. **MLflow (Model Registry & Tracking)**
- **What it does**: Keeps track of all trained models and experiments
- **Why we use it**: Version control for ML models (like Git for code)
- **What's stored**: Models, metrics, hyperparameters, training history
- **Analogy**: Like a library catalog that tracks all your books (models)

#### 6. **Feast (Feature Store)**
- **What it does**: Manages feature data (the inputs to ML models)
- **Why we use it**: Ensures consistency between training and serving
- **What's stored**: Feature definitions, computed features
- **Analogy**: Like a recipe book that ensures everyone uses the same ingredients

#### 7. **Airflow (Orchestrator)**
- **What it does**: Coordinates complex workflows (the "boss")
- **Why we use it**: Automates multi-step processes
- **What it runs**: Data pipelines, training jobs, evaluation tasks
- **Analogy**: Like a project manager who schedules and monitors tasks

#### 8. **FastAPI (REST API)**
- **What it does**: Provides a web interface for the system
- **Why we use it**: Allows other applications to use our models
- **What it serves**: Predictions, model info, system status
- **Analogy**: Like a receptionist who answers questions and fulfills requests

#### 9. **CLI (Command Line Interface)**
- **What it does**: Allows users to run commands from the terminal
- **Why we use it**: Direct control, automation via scripts
- **What it runs**: All operations (train, predict, evaluate, etc.)
- **Analogy**: Like keyboard shortcuts instead of clicking menus

---

## 4. Data Flow & Storage

### Where Data Lives at Each Stage

Think of data moving through the system like raw materials in a factory becoming finished products.

```
Stage 1: RAW DATA (Just arrived from simulation)
  Location: MinIO bucket: slidex/raw/
  Format:   Parquet files
  Example:  slidex/raw/arm/dataset_arm_O0.parquet
           ↓
Stage 2: CLEANED DATA (Quality controlled)
  Location: MinIO bucket: slidex/cleaned/
  Format:   Parquet files
  Example:  slidex/cleaned/arm/dataset_arm_O0_cleaned.parquet
           ↓
Stage 3: FEATURES (Engineered)
  Location: MinIO bucket: slidex/features/
  Format:   Parquet files
  Example:  slidex/features/arm/dataset_arm_O0_features.parquet
           ↓
Stage 4: SPLITS (Divided for training)
  Location: MinIO bucket: slidex/splits/
  Format:   Parquet files (train/val/test)
  Example:  slidex/splits/arm/dataset_arm_O0_train.parquet
            slidex/splits/arm/dataset_arm_O0_val.parquet
            slidex/splits/arm/dataset_arm_O0_test.parquet
           ↓
Stage 5: MODELS (Trained)
  Location: MLflow Model Registry
  Format:   Pickle/Joblib + metadata
  Example:  slidex-arm-clockCycles (version 1, 2, 3...)
           ↓
Stage 6: PREDICTIONS (Results)
  Location: Redis cache + API responses
  Format:   JSON
  Example:  {"prediction": 1234.56, "model": "slidex-arm-clockCycles"}
```

### MinIO Storage Structure

MinIO organizes files in **buckets** (like folders):

```
slidex/                          (Main bucket)
│
├── raw/                         (Original simulation data)
│   ├── arm/
│   │   ├── dataset_arm_O0.parquet
│   │   ├── dataset_arm_O1.parquet
│   │   └── dataset_arm_O2.parquet
│   ├── atmega/
│   ├── leon3/
│   ├── riscv/
│   ├── thumb/
│   └── artix7/
│
├── cleaned/                     (After quality checks)
│   ├── arm/
│   │   └── dataset_arm_O0_cleaned.parquet
│   └── ...
│
├── features/                    (After feature engineering)
│   ├── arm/
│   │   └── dataset_arm_O0_features.parquet
│   └── ...
│
├── splits/                      (Train/validation/test sets)
│   ├── arm/
│   │   ├── dataset_arm_O0_train.parquet    (70% of data)
│   │   ├── dataset_arm_O0_val.parquet      (15% of data)
│   │   └── dataset_arm_O0_test.parquet     (15% of data)
│   └── ...
│
└── artifacts/                   (Plots, reports, exports)
    ├── feature_importance_plots/
    ├── evaluation_reports/
    └── drift_reports/
```

### MLflow Model Registry Structure

MLflow tracks every model with **versions** and **stages**:

```
Model: slidex-arm-clockCycles
├── Version 1 (Stage: None)
│   ├── Created: 2026-01-15
│   ├── Algorithm: RandomForest
│   ├── Metrics: MAE=45.3, R²=0.92
│   └── Artifacts: model.pkl, feature_importance.png
│
├── Version 2 (Stage: Staging)
│   ├── Created: 2026-01-20
│   ├── Algorithm: XGBoost
│   ├── Metrics: MAE=38.1, R²=0.94
│   └── Artifacts: model.pkl, feature_importance.png
│
└── Version 3 (Stage: Production) ← Currently used for predictions
    ├── Created: 2026-01-25
    ├── Algorithm: LightGBM
    ├── Metrics: MAE=35.7, R²=0.95
    └── Artifacts: model.pkl, feature_importance.png
```

**Stage Meanings**:
- **None**: Just trained, not yet tested
- **Staging**: Being tested, not yet in production
- **Production**: Currently used for real predictions

### PostgreSQL Database Tables

PostgreSQL stores **metadata** (data about data):

```
Table: data_splits
├── Columns: id, isa, version, split_type, num_rows, created_at
├── Purpose: Track train/val/test splits
└── Example Row: {id: 1, isa: "arm", split_type: "train", num_rows: 5000}

Table: model_versions
├── Columns: id, model_name, version, stage, metrics, created_at
├── Purpose: Track model versions and promotions
└── Example Row: {model_name: "slidex-arm-clockCycles", version: 3, stage: "Production"}

Table: feature_registry
├── Columns: id, feature_name, description, data_type, isa
├── Purpose: Catalog of all available features
└── Example Row: {feature_name: "Halstead_Volume", description: "Code volume metric"}

Table: evaluation_runs
├── Columns: id, model_name, version, test_mae, test_r2, evaluated_at
├── Purpose: Track model evaluation results
└── Example Row: {model_name: "slidex-arm-clockCycles", test_mae: 35.7}

Table: drift_reports
├── Columns: id, model_name, drift_detected, severity, created_at
├── Purpose: Monitor model performance degradation
└── Example Row: {model_name: "slidex-arm-clockCycles", drift_detected: false}
```

### Redis Cache Structure

Redis stores **temporary data** for speed:

```
Key Pattern: features:{isa}:{id}
Value: Serialized feature vector (binary data)
TTL: 1 hour (then automatically deleted)
Purpose: Avoid recomputing features for recent predictions

Key Pattern: predictions:{input_hash}
Value: {"prediction": 1234.56, "model_version": 3, "timestamp": "..."}
TTL: 30 minutes
Purpose: Return cached predictions for identical inputs

Key Pattern: model:{isa}:{target}:meta
Value: {"version": 3, "loaded_at": "...", "algorithm": "LightGBM"}
TTL: Persistent (until model update)
Purpose: Track which model version is currently loaded in memory
```

---

## 5. The Complete MLOps Pipeline

### Overview: From Simulation to Prediction

The pipeline has **9 stages**. Think of it like an assembly line:

```
Embedded C Code
     ↓
[1. SIMULATION] → Raw CSV files
     ↓
[2. INGESTION] → Parsed and stored in MinIO
     ↓
[3. VALIDATION & CLEANING] → Clean, validated data
     ↓
[4. FEATURE ENGINEERING] → Derived features added
     ↓
[5. FEATURE SELECTION & SPLITTING] → Train/Val/Test sets
     ↓
[6. TRAINING] → 35+ models trained per target
     ↓
[7. EVALUATION] → Best model selected
     ↓
[8. PROMOTION] → Model moved to Production
     ↓
[9. INFERENCE] → Predictions served
```

Let's explore each stage in detail.

---

### Stage 1: SIMULATION (SLIDE-x Container)

**What Happens Here**:
- You provide embedded C code (e.g., a sorting algorithm, image processing function)
- SLIDE-x compiles the code for different processors (ARM, RISC-V, etc.)
- The simulator runs the code and measures performance
- Results are saved in CSV files

**Input**: C source code files
**Output**: CSV files with ~180-190 columns

**Example CSV Columns**:
```
inputName, DEVICE, BOARD, FUNCTION, OPT_FLAG, ...
Total_Operators, Total_Operands, Volume, Difficulty, ...
Sloc, Cyclomatic_Complexity, Decision_Point, ...
ADD, SUB, MUL, DIV, MOD, ...
for_stmt, while_stmt, if_stmt, ...
text, data, bss, clockCycles, assemblyInstr (← TARGET COLUMNS)
```

**Duration**: Minutes to hours (depends on code complexity)

**Command**:
```bash
make simulate
```

---

### Stage 2: INGESTION

**What Happens Here**:
- CSV files are discovered in the `/data/raw/` directory
- ISA type is auto-detected from filename (e.g., `dataset_arm_O0.csv` → ARM)
- Data is parsed and converted to efficient Parquet format
- Files are uploaded to MinIO object storage

**Why Parquet?**
- **Smaller**: Compressed, uses less disk space
- **Faster**: Columnar format, queries are quicker
- **Better**: Preserves data types, metadata

**Input**: Raw CSV files
**Output**: Parquet files in MinIO (`slidex/raw/`)

**Example Flow**:
```
/data/raw/dataset_arm_O0.csv (200 MB)
     ↓
Parse CSV → Detect ISA = ARM
     ↓
Convert to Parquet (50 MB - 75% smaller!)
     ↓
Upload to MinIO: slidex/raw/arm/dataset_arm_O0.parquet
```

**Command**:
```bash
slidex-ml ingest /data/raw --isa arm
```

**Technical Details**:
- Service: `services.ingestion.parser`
- ISA Detection: Regex pattern matching on filename
- Validation: Column count, required columns present
- Metadata: Filename, ISA, timestamp stored in PostgreSQL

---

### Stage 3: VALIDATION & CLEANING

**What Happens Here**:
This is like **quality control** in a factory. We check the data and fix problems:

1. **Normalize Column Names**
   - `clock_cycles` → `clockCycles`
   - `ClockCycles` → `clockCycles`
   - Ensures consistency

2. **Handle Missing Values**
   - Strategy: Fill with median (middle value)
   - Why median? Less affected by outliers than mean
   - Example: [1, 2, 3, 1000] → median=2.5, mean=251.5

3. **Remove Duplicates**
   - Identical rows deleted
   - Keeps data clean

4. **Remove Outliers**
   - Method: Z-score (standard deviations from mean)
   - Threshold: ±3 standard deviations
   - Why? Extreme values can skew model training
   - Example: If most programs take 100-500 cycles, but one takes 1,000,000 cycles (bug?), remove it

5. **Coerce Data Types**
   - Text columns → string
   - Numeric columns → float
   - Prevents "TypeError" issues

**Input**: Raw Parquet from MinIO
**Output**: Cleaned Parquet in MinIO (`slidex/cleaned/`)

**Example**:
```
Before Cleaning: 10,000 rows
After Cleaning:   9,543 rows (457 removed)

Reasons:
- 123 duplicate rows
- 234 rows with missing critical values
- 100 rows with extreme outliers
```

**Commands**:
```bash
slidex-ml validate arm  # Check quality (doesn't modify data)
slidex-ml clean arm     # Actually clean the data
```

**Technical Details**:
- Service: `services.validation.cleaner` + `services.validation.quality`
- Outlier Method: IQR (Interquartile Range) or Z-score
- Quality Metrics: Completeness, validity, consistency scores
- Reports: Saved to MinIO artifacts folder

---

### Stage 4: FEATURE ENGINEERING

**What Happens Here**:
We create **new features** (input variables) from the raw data. Think of it like making ingredients from raw materials.

**Why?**
- Raw data alone might not be enough
- Combining features can reveal patterns
- Example: Instead of just "length" and "width", calculate "area = length × width"

**Derived Features**:

1. **Halstead Derived Metrics**
   - `computed_volume = vocabulary × log2(program_length)`
   - `computed_difficulty = (unique_operators / 2) × (total_operands / unique_operands)`
   - `effort_ratio = effort / expected_effort`

2. **Complexity Ratios**
   - `complexity_density = cyclomatic_complexity / sloc`
   - `decision_density = decision_points / sloc`
   - `function_call_density = function_calls / sloc`

3. **Operator Aggregates**
   - `total_arithmetic_ops = ADD + SUB + MUL + DIV + MOD`
   - `total_comparison_ops = EQ + NEQ + LT + GT + LEQ + GEQ`
   - `total_logical_ops = AND + OR + NOT`
   - `total_bitwise_ops = AND_BIT + OR_BIT + XOR_BIT + LSHIFT + RSHIFT`

4. **Control Flow Features**
   - `total_loops = for_stmt + while_stmt + do_while_stmt`
   - `total_conditionals = if_stmt + switch_stmt`
   - `nesting_complexity = max_nesting_level × total_conditionals`

5. **Type Declaration Features**
   - `total_int_types = int_decl + short_decl + long_decl`
   - `total_float_types = float_decl + double_decl`
   - `ptr_array_ratio = pointer_decl / array_decl` (if array_decl > 0)

**Input**: Cleaned Parquet
**Output**: Features Parquet in MinIO (`slidex/features/`)

**Example**:
```
Before: 180 columns
After:  215 columns (35 new derived features)
```

**Command**:
```bash
slidex-ml engineer arm
```

**Technical Details**:
- Service: `services.feature_engineering.engineer`
- Feature Computation: Pandas DataFrame operations
- Validation: Check for NaN, Inf values
- Logging: Feature statistics saved for monitoring

---

### Stage 5: FEATURE SELECTION & SPLITTING

**What Happens Here**:
Two major tasks: **select the best features** and **split data** for training.

#### A. Feature Selection

**Why?**
- Not all features are useful
- Some features are redundant (highly correlated)
- Fewer features = faster training, less overfitting

**Methods**:

1. **Correlation-Based**
   - Measures linear relationship with target
   - Range: -1 (negative) to +1 (positive)
   - Example: If `sloc` has correlation 0.85 with `clockCycles`, it's a strong predictor

2. **Random Forest Importance**
   - Trains a Random Forest model
   - Measures how much each feature improves predictions
   - More "important" features split data better

3. **Mutual Information**
   - Measures statistical dependency (linear + non-linear)
   - Higher MI = more information shared with target
   - Example: MI=2.5 means the feature provides 2.5 "bits" of information

4. **Combined (Ensemble)**
   - Weighted average of all three methods
   - Weights: 20% correlation + 50% RF + 30% MI
   - More robust than any single method

**Pruning**:
- Remove features with pairwise correlation > 0.95
- Why? If Feature A and Feature B are 95% correlated, they're redundant
- Keeps the one with higher importance

**PCA (Principal Component Analysis)**:
- Optional dimensionality reduction
- Transforms features into "principal components"
- Keeps components that preserve 95% of variance
- Example: 200 features → 85 components (still 95% of information)

#### B. Data Splitting

**Why Split?**
- **Training Set (70%)**: Used to train models
- **Validation Set (15%)**: Used to tune hyperparameters
- **Test Set (15%)**: Used to evaluate final model (never seen during training)

**Analogy**: Like studying for an exam:
- Training = Practice problems you study from
- Validation = Practice tests to check your progress
- Test = Final exam (you don't know the questions beforehand)

**Stratification**: Ensures each split has similar distribution of target values

**Input**: Features Parquet
**Output**: 3 Parquet files in MinIO (`slidex/splits/`)

**Example**:
```
Total: 10,000 samples
├── Train: 7,000 samples (70%)
├── Val:   1,500 samples (15%)
└── Test:  1,500 samples (15%)
```

**Command**:
```bash
slidex-ml split arm
```

**Technical Details**:
- Service: `services.feature_engineering.selector` + `services.feature_engineering.splitter`
- Selection: scikit-learn SelectKBest, RandomForestRegressor
- Pruning: Pandas correlation matrix
- PCA: scikit-learn PCA with StandardScaler
- Splitting: scikit-learn train_test_split with stratification

---

### Stage 6: TRAINING (AutoML - Single Target)

**What Happens Here**:
This is the **core** of the ML pipeline. For **each target** (e.g., clockCycles):

1. Load train and validation data
2. **Exclude ALL target columns** from features (prevent data leakage)
3. Train **35+ different model types**
4. Evaluate each model on validation data
5. Select the best model (lowest MAE - Mean Absolute Error)
6. Register the model in MLflow as `slidex-{isa}-{target}`

**Why 35+ Models?**
Different algorithms excel at different patterns:
- Linear models: Fast, interpretable, good for linear relationships
- Trees: Handle non-linear relationships, feature interactions
- Boosting: Combines weak models into a strong one
- Neural networks: Can learn complex patterns

**Training Process for ONE Target**:
```
1. Load data
   slidex/splits/arm/dataset_arm_O0_train.parquet

2. Split features from target
   Features (X): All columns EXCEPT targets (180-190 columns)
   Target (y): clockCycles column

3. For each of 35+ models:
   a. Initialize model with default hyperparameters
   b. Fit model on training data
   c. Predict on validation data
   d. Calculate metrics (MAE, RMSE, R², MAPE)
   e. Run 5-fold cross-validation
   f. Log to MLflow (params, metrics, model artifact)

4. Compare all models
   Sort by MAE (lowest = best)

5. Select best model
   Example: LightGBM with MAE=35.7

6. Register in MLflow
   Name: slidex-arm-clockCycles
   Version: 1
   Stage: None
```

**For ARM with 5 Targets**:
This process runs **5 times** (once per target), producing **5 models**:
- `slidex-arm-text`
- `slidex-arm-data`
- `slidex-arm-bss`
- `slidex-arm-clockCycles`
- `slidex-arm-assemblyInstr`

**Cross-Validation**:
- Splits training data into 5 folds
- Trains on 4 folds, validates on 1 fold (rotates)
- Averages results to estimate generalization performance
- Why? More robust than single train/val split

**Input**: Train and validation splits from MinIO
**Output**: Trained models in MLflow Registry

**Duration**: Minutes to hours (depends on data size and model complexity)

**Commands**:
```bash
# Train single target
slidex-ml train arm --target clockCycles

# Train ALL targets for ISA (5 models for ARM)
slidex-ml train-all arm

# Train specific model type
slidex-ml train arm --target clockCycles --model xgboost
```

**Technical Details**:
- Service: `services.training.trainer`
- Model Factory: `_build_model()` function handles 35+ types
- Tracking: MLflow logs params, metrics, artifacts
- Preprocessing: StandardScaler for SVM/MLP/SGD, PolynomialFeatures for Polynomial
- Parallel: Models trained sequentially (parallelization possible but memory-intensive)

---

### Stage 7: EVALUATION

**What Happens Here**:
Test the registered models on **unseen test data** to verify performance.

**Metrics Calculated**:

1. **MAE (Mean Absolute Error)**
   - Average of |predicted - actual|
   - Example: MAE=35.7 means predictions are off by ~36 units on average
   - **Lower is better**

2. **RMSE (Root Mean Squared Error)**
   - Square root of average squared errors
   - Penalizes large errors more than MAE
   - Example: RMSE=52.3
   - **Lower is better**

3. **R² (R-squared / Coefficient of Determination)**
   - Proportion of variance explained by the model
   - Range: 0 to 1 (negative possible if model is terrible)
   - Example: R²=0.95 means model explains 95% of variance
   - **Higher is better** (1.0 = perfect)

4. **MAPE (Mean Absolute Percentage Error)**
   - Average of |predicted - actual| / |actual| × 100%
   - Example: MAPE=8.5% means predictions are off by ~8.5% on average
   - **Lower is better**

5. **Explained Variance**
   - Similar to R², measures how much variance is captured
   - Range: 0 to 1
   - **Higher is better**

**Regression Detection**:
- Compares current model performance to baseline
- If MAE increases by >10%, flags as "regression"
- Triggers alerts for investigation

**Ground Truth Evaluation**:
- Optional: Compare predictions to actual hardware measurements
- Why? Simulation data might differ from real hardware
- Example: Predicted 1000 cycles, actual hardware measured 1050 cycles

**Input**: Test split from MinIO + trained models from MLflow
**Output**: Evaluation metrics in PostgreSQL + reports in MinIO

**Commands**:
```bash
# Evaluate single target
slidex-ml evaluate arm --target clockCycles

# Evaluate ALL targets for ISA
slidex-ml evaluate-all arm
```

**Example Output**:
```
Model: slidex-arm-clockCycles (version 3)
─────────────────────────────────────────
MAE:               35.7
RMSE:              52.3
R²:                0.95
MAPE:              8.5%
Explained Variance: 0.96
─────────────────────────────────────────
Status: PASS (no regression detected)
```

**Technical Details**:
- Service: `services.evaluation.evaluator`
- Metrics: scikit-learn metrics functions
- Drift Detection: Evidently library (statistical tests)
- Reports: HTML reports with plots saved to MinIO artifacts

---

### Stage 8: PROMOTION

**What Happens Here**:
Move a model through **stages** based on performance:

**Stages**:
1. **None**: Just trained, not yet approved
2. **Staging**: Being tested in a staging environment
3. **Production**: Approved for real-world use

**Workflow**:
```
Train Model
    ↓
Register (Stage: None)
    ↓
Evaluate on Test Data
    ↓
If Good → Promote to Staging
    ↓
Test in Staging Environment
    ↓
If Still Good → Promote to Production
    ↓
Used for Real Predictions
```

**Versioning**:
- Every training run creates a new version
- Old versions are never deleted (reproducibility)
- Can roll back to previous version if needed

**Example**:
```
slidex-arm-clockCycles
├── Version 1 (Stage: None)       ← First attempt, not great
├── Version 2 (Stage: None)       ← Second attempt, better
├── Version 3 (Stage: Staging)    ← Currently testing
└── Version 4 (Stage: Production) ← Currently in use
```

**Command**:
```bash
# Promote to Staging
slidex-ml promote arm --target clockCycles 4 --stage Staging

# Promote to Production
slidex-ml promote arm --target clockCycles 4 --stage Production
```

**Technical Details**:
- Service: `services.training.registry`
- Backend: MLflow Model Registry API
- Permissions: Can be controlled via MLflow (who can promote)
- Audit Trail: All promotions logged with timestamp and user

---

### Stage 9: INFERENCE (Serving Predictions)

**What Happens Here**:
Use a trained model to make predictions on new data.

**Flow**:
```
1. User provides new feature data (CSV or JSON)

2. System loads production model from MLflow
   Name: slidex-arm-clockCycles
   Version: 4 (Production stage)

3. Preprocessing (if needed)
   - Standardize features (same as training)
   - Handle missing values

4. Model prediction
   model.predict(features) → 1234.56

5. Cache result in Redis (30 min TTL)
   Key: predictions:{hash}
   Value: {"prediction": 1234.56, "timestamp": "..."}

6. Return result to user
```

**Caching Benefits**:
- If same input comes again within 30 minutes → instant response (from Redis)
- If different input → model prediction (a bit slower, but still fast)
- Example: 1ms (cached) vs 50ms (model prediction)

**API Endpoint**:
```
POST /api/v1/predict/single
Body: {
  "isa": "arm",
  "target": "clockCycles",
  "features": { ... }
}
Response: {
  "prediction": 1234.56,
  "model": "slidex-arm-clockCycles",
  "version": 4,
  "timestamp": "2026-02-07T10:30:00Z"
}
```

**Commands**:
```bash
# CLI
slidex-ml predict arm --target clockCycles input.csv

# Output
Predictions for arm/clockCycles (1000 samples):
  Sample 1: 1234.56
  Sample 2: 987.34
  Sample 3: 1456.78
  ...
```

**Technical Details**:
- Service: `services.inference.predictor` + `services.inference.cache`
- Model Loading: MLflow Python API
- Caching: Redis with SHA-256 hash of input
- API: FastAPI with Pydantic validation
- Batch Prediction: Supports vectorized operations for speed

---

## 6. Supported Hardware Architectures (ISAs)

### What is an ISA?

**ISA** = Instruction Set Architecture

Think of it as the **language** a processor understands. Just like humans speak different languages (English, Spanish, Chinese), processors have different instruction sets (ARM, RISC-V, x86).

**Analogy**:
- ISA = Language
- Program = Book
- Processor = Person reading the book

A book written in English needs an English-speaking person to read it. A program compiled for ARM needs an ARM processor to execute it.

### Software ISAs (5 types)

These are **microprocessors** and **microcontrollers** used in embedded systems:

| ISA | Full Name | Common Uses | Examples |
|-----|-----------|-------------|----------|
| **ARM** | ARM Architecture | Smartphones, tablets, IoT devices | Apple M1/M2, Raspberry Pi |
| **Atmega** | AVR Atmega328p | Small embedded systems | Arduino Uno |
| **Leon3** | Leon3 SPARC V8 | Space applications (radiation-resistant) | Satellites, spacecraft |
| **RISC-V** | RISC-V RV32I | Open-source, growing adoption | SiFive boards, custom chips |
| **Thumb** | ARM Thumb (ARMv6-M) | Ultra-low-power microcontrollers | ARM Cortex-M series |

### Hardware ISA (1 type)

This is an **FPGA** (Field-Programmable Gate Array):

| ISA | Full Name | Common Uses | Examples |
|-----|-----------|-------------|----------|
| **Artix-7** | Xilinx Artix-7 xc7a100t | Reconfigurable hardware, prototyping | FPGA development boards |

**What's an FPGA?**
- Think of it like LEGO blocks for circuits
- You can build custom hardware by connecting logic blocks
- Reconfigurable: reprogram to create different circuits

### Target Metrics by ISA

#### Software ISAs (ARM, Atmega, Leon3, RISC-V, Thumb)

Each SW ISA has **5 target metrics** to predict:

| Target | Description | Unit | Example Value |
|--------|-------------|------|---------------|
| **text** | Code segment size | bytes | 4096 |
| **data** | Initialized data segment size | bytes | 512 |
| **bss** | Uninitialized data segment size | bytes | 256 |
| **clockCycles** | Execution time in clock cycles | cycles | 1234 |
| **assemblyInstr** | Number of assembly instructions | count | 145 |

**What do these mean?**

- **text**: How much memory your compiled code occupies
- **data**: How much memory your initialized variables use (e.g., `int x = 10;`)
- **bss**: How much memory your uninitialized variables use (e.g., `int y;`)
- **clockCycles**: How long the program takes to run (in processor clock ticks)
- **assemblyInstr**: How many low-level instructions the code compiles to

**Example**:
```c
// Simple C function
int sum(int a, int b) {
    return a + b;
}

// Metrics for ARM:
// text: 32 bytes (compiled code size)
// data: 0 bytes (no initialized globals)
// bss: 0 bytes (no uninitialized globals)
// clockCycles: 12 (execution time)
// assemblyInstr: 4 (add, move, return, etc.)
```

#### Hardware ISA (Artix-7)

The HW ISA has **9 target metrics** to predict:

| Target | Description | Unit | Example Value |
|--------|-------------|------|---------------|
| **DSP** | DSP48 block utilization | count | 120 |
| **BRAM** | Block RAM utilization | count | 45 |
| **Flip_Flop** | Flip-flop register utilization | count | 8523 |
| **Area** | Total logic area (LUTs) | count | 15670 |
| **min_Slack** | Minimum timing slack | nanoseconds | 0.25 |
| **Max_Freq** | Maximum operating frequency | MHz | 250.0 |
| **Clock_Cycles** | Hardware execution cycles | cycles | 5432 |
| **Time** | Execution time | nanoseconds | 21.7 |
| **Energy** | Energy consumption | nanojoules | 123.4 |

**What do these mean?**

- **DSP**: Special blocks for fast math (multiplication, accumulation)
- **BRAM**: Embedded memory blocks (like RAM on the chip)
- **Flip_Flop**: Basic memory elements (store one bit each)
- **Area**: How much physical space the design occupies on the FPGA
- **min_Slack**: Timing margin (positive = meets timing, negative = too slow)
- **Max_Freq**: Fastest clock speed the design can run at
- **Clock_Cycles**: How many clock ticks the hardware takes to complete
- **Time**: Real-world execution time (Clock_Cycles / Max_Freq)
- **Energy**: Power consumed during execution

**Example**:
```
// Image filter implemented on FPGA
// Metrics:
// DSP: 64 (uses 64 multiplier blocks)
// BRAM: 20 (uses 20 memory blocks for image buffer)
// Flip_Flop: 5000 (5000 registers for state)
// Area: 8000 LUTs (occupies 8000 logic units)
// min_Slack: 0.5 ns (timing is okay, 0.5ns margin)
// Max_Freq: 200 MHz (can run up to 200 million cycles/sec)
// Clock_Cycles: 10,000 (takes 10,000 cycles to process)
// Time: 50 microseconds (10,000 / 200 MHz)
// Energy: 250 nJ (power consumption)
```

### Model Count Summary

```
Software Models (5 ISAs × 5 targets):
├── ARM:    5 models
├── Atmega: 5 models
├── Leon3:  5 models
├── RISC-V: 5 models
└── Thumb:  5 models
            ───────
            25 models

Hardware Models (1 ISA × 9 targets):
└── Artix-7: 9 models

TOTAL: 34 single-target models
```

---

## 7. Machine Learning Models

### Why 35+ Different Models?

**The No Free Lunch Theorem**: There's no single "best" algorithm for all problems. Different models excel at different patterns.

**Analogy**: Tools in a toolbox
- Hammer: Great for nails, terrible for screws
- Screwdriver: Great for screws, terrible for nails
- Multi-tool: Okay at everything, great at nothing

Similarly:
- Linear Regression: Fast, interpretable, good for linear patterns
- Random Forest: Handles non-linear patterns, robust to outliers
- XGBoost: Often wins competitions, but complex and slower

### The 12 Model Categories

#### 1. Linear Models (13 models)

**What they do**: Find a straight-line (or hyperplane) relationship between features and target.

**Formula**: `y = w₁×x₁ + w₂×x₂ + ... + b`

**When to use**:
- Fast training and prediction
- Interpretable (can see feature weights)
- Good when relationship is roughly linear

**Models**:

| Model | Special Feature | When to Use |
|-------|----------------|-------------|
| **Linear Regression (OLS)** | Basic, no regularization | Lots of data, low noise |
| **Ridge (L2)** | Penalizes large weights | Prevents overfitting |
| **Lasso (L1)** | Can zero out features | Feature selection |
| **ElasticNet** | Combination of Ridge + Lasso | Correlated features |
| **Bayesian Ridge** | Probabilistic | Uncertainty estimates |
| **LARS** | Fast for high-dimensional data | Many features |
| **Huber** | Robust to outliers | Noisy data |
| **Quantile** | Predicts percentiles | Want prediction intervals |
| **Theil-Sen** | Robust median-based | Very noisy data |
| **RANSAC** | Ignores outliers | Outlier-heavy data |
| **Passive Aggressive** | Online learning | Streaming data |
| **SGD** | Stochastic gradient descent | Huge datasets |
| **Polynomial** | Non-linear via feature expansion | Curved relationships |

**Example**:
```
Problem: Predict clock cycles from SLOC (source lines of code)
Pattern: More lines → more cycles (roughly linear)
Best Model: Ridge Regression
Result: y = 2.5 × SLOC + 50
```

#### 2. Support Vector Machines (3 models)

**What they do**: Find optimal decision boundary with maximum margin.

**Intuition**: Draw a line (or hyperplane) that separates data with the widest possible gap.

**When to use**:
- High-dimensional data
- Clear margin of separation
- Small to medium datasets

**Models**:

| Model | Kernel | When to Use |
|-------|--------|-------------|
| **SVR** | RBF (radial basis function) | Non-linear patterns |
| **LinearSVR** | Linear | Linear patterns, faster |
| **Nu-SVR** | RBF with nu parameter | Control support vectors |

**Example**:
```
Problem: Predict energy consumption
Pattern: Complex non-linear relationship
Best Model: SVR with RBF kernel
```

#### 3. Nearest Neighbors (2 models)

**What they do**: Predict based on similar past examples.

**Intuition**: "Tell me who your neighbors are, and I'll tell you who you are."

**When to use**:
- Simple to understand
- No training phase (lazy learning)
- Small datasets

**Models**:

| Model | How It Works | When to Use |
|-------|--------------|-------------|
| **K-Neighbors (KNN)** | Average of K nearest neighbors | General use |
| **Radius Neighbors** | Average of neighbors within radius | Variable density data |

**Example**:
```
Problem: Predict clock cycles for new program
Process:
1. Find 5 most similar programs (by features)
2. Average their clock cycles: (1000 + 1200 + 950 + 1100 + 1050) / 5 = 1060
3. Prediction: 1060 cycles
```

#### 4. Decision Trees (2 models)

**What they do**: Make predictions by asking a series of yes/no questions.

**Intuition**: Like a flowchart or game of "20 questions".

**When to use**:
- Interpretable (can visualize tree)
- Handles non-linear relationships
- No feature scaling needed

**Models**:

| Model | Special Feature | When to Use |
|-------|----------------|-------------|
| **Decision Tree** | Standard CART algorithm | Interpretability needed |
| **Extra Tree** | Random splits (faster) | Speed over accuracy |

**Example**:
```
Predict clock cycles:
Is SLOC > 100?
├─ Yes: Is Cyclomatic Complexity > 20?
│  ├─ Yes: Predict 5000 cycles
│  └─ No:  Predict 2000 cycles
└─ No:  Predict 500 cycles
```

#### 5. Ensemble: Bagging (3 models)

**What they do**: Train multiple trees on random subsets of data, average predictions.

**Intuition**: "Wisdom of crowds" - average opinion of many is better than one.

**When to use**:
- Reduce overfitting
- Improve stability
- High variance models

**Models**:

| Model | How It Works | When to Use |
|-------|--------------|-------------|
| **Random Forest** | Random features per split | General use, very popular |
| **Extra Trees** | Random splits | Even faster than RF |
| **Bagging** | Bootstrap aggregating | Any base model |

**Example**:
```
Random Forest:
Train 100 trees on random subsets:
Tree 1 predicts: 1000
Tree 2 predicts: 1200
Tree 3 predicts: 950
...
Tree 100 predicts: 1050

Average: 1060 cycles
```

#### 6. Ensemble: Boosting (6 models)

**What they do**: Train trees sequentially, each fixing errors of the previous.

**Intuition**: Like a team where each member focuses on the hardest problems.

**When to use**:
- Best performance (often wins competitions)
- Willing to trade speed for accuracy
- Lots of data

**Models**:

| Model | Special Feature | When to Use |
|-------|----------------|-------------|
| **Gradient Boosting** | Classic algorithm | Good baseline |
| **AdaBoost** | Adaptive boosting | Simple implementation |
| **HistGradientBoosting** | Histogram-based (faster) | Large datasets |
| **XGBoost** | Optimized, parallel | Competition winner |
| **LightGBM** | Leaf-wise growth (faster) | Very large datasets |
| **CatBoost** | Handles categorical features | Mixed data types |

**Example**:
```
XGBoost training:
Round 1: Train tree, errors = [100, -50, 80, ...]
Round 2: Train tree to predict errors, new errors = [20, -10, 15, ...]
Round 3: Train tree to predict new errors, ...
...
Round 100: Very small errors

Final prediction = sum of all trees
```

#### 7. Ensemble: Meta-Learning (2 models)

**What they do**: Combine predictions from multiple diverse models.

**Intuition**: Like asking multiple experts and synthesizing their advice.

**Models**:

| Model | How It Works | When to Use |
|-------|--------------|-------------|
| **Stacking** | Train meta-model on base model predictions | Maximum performance |
| **Voting** | Average or majority vote | Simple ensemble |

**Example**:
```
Stacking:
Base Models:
├─ RandomForest predicts: 1000
├─ XGBoost predicts: 1200
└─ LinearRegression predicts: 950

Meta-Model (Ridge):
Input: [1000, 1200, 950]
Output: 1080 (learned optimal combination)
```

#### 8. Gaussian Process (1 model)

**What it does**: Models function as a distribution over functions.

**Intuition**: Instead of single prediction, gives probability distribution.

**When to use**:
- Need uncertainty estimates
- Small datasets
- Smooth functions

**Example**:
```
GP Prediction:
Mean: 1060 cycles
Std Dev: 50 cycles
95% Confidence Interval: [960, 1160]

Interpretation: "I'm 95% confident the true value is between 960 and 1160."
```

#### 9. Neural Network (1 model)

**What it does**: Learns complex non-linear patterns through layers of neurons.

**Intuition**: Inspired by brain, learns hierarchical representations.

**When to use**:
- Very complex patterns
- Lots of data
- Computational resources available

**Model**:

| Model | Architecture | When to Use |
|-------|-------------|-------------|
| **MLP (Multi-Layer Perceptron)** | 3 hidden layers (128, 64, 32 neurons) | Complex non-linear patterns |

**Example**:
```
MLP Architecture:
Input Layer (180 features)
    ↓
Hidden Layer 1 (128 neurons, ReLU activation)
    ↓
Hidden Layer 2 (64 neurons, ReLU activation)
    ↓
Hidden Layer 3 (32 neurons, ReLU activation)
    ↓
Output Layer (1 neuron, linear)
    ↓
Prediction: 1060 cycles
```

#### 10. Generalized Linear Models (3 models)

**What they do**: Linear models with non-Gaussian target distributions.

**When to use**:
- Non-normal target distributions
- Count data, always-positive data

**Models**:

| Model | Distribution | When to Use |
|-------|-------------|-------------|
| **Gamma** | Gamma distribution | Always positive, right-skewed |
| **Poisson** | Poisson distribution | Count data |
| **Tweedie** | Tweedie distribution | Zero-inflated positive data |

**Example**:
```
Problem: Predict execution time (always positive, right-skewed)
Distribution: Gamma
Model: GammaRegressor
```

#### 11. Bayesian (1 model)

**What it does**: Automatic relevance determination - learns which features matter.

**When to use**:
- Automatic feature selection
- Uncertainty quantification
- Many features, few relevant

**Model**:

| Model | Special Feature | When to Use |
|-------|----------------|-------------|
| **ARD Regression** | Automatic feature pruning | High-dimensional sparse data |

#### 12. Kernel Methods (1 model)

**What they do**: Linear regression in transformed feature space.

**Intuition**: Project data to higher dimension where it's linearly separable.

**Model**:

| Model | Kernel | When to Use |
|-------|--------|-------------|
| **Kernel Ridge** | RBF kernel | Non-linear patterns, regularization |

---

### Model Selection Process

Our AutoML system trains all 35+ models and selects the best:

```
1. Train all models on training data
2. Evaluate on validation data
3. Compute metrics (MAE, RMSE, R²)
4. Rank by MAE (lower is better)
5. Select best model
6. Register in MLflow

Example Results:
┌─────────────────────┬──────┬───────┬──────┐
│ Model               │ MAE  │ RMSE  │  R²  │
├─────────────────────┼──────┼───────┼──────┤
│ LightGBM            │ 35.7 │ 52.3  │ 0.95 │ ← Best
│ XGBoost             │ 38.1 │ 55.7  │ 0.94 │
│ RandomForest        │ 42.5 │ 61.2  │ 0.92 │
│ Ridge               │ 45.3 │ 65.4  │ 0.91 │
│ LinearRegression    │ 48.9 │ 70.1  │ 0.89 │
│ ...                 │ ...  │ ...   │ ...  │
└─────────────────────┴──────┴───────┴──────┘
```

---

## 8. Airflow Orchestration

### What is Airflow?

**Apache Airflow** is like a **project manager** for data pipelines.

**Analogy**: Think of building a house:
1. Pour foundation (must finish before next step)
2. Frame walls (must finish before next step)
3. Install roof
4. Wire electricity
5. Paint

Airflow ensures tasks run in the right order, handles failures, and monitors progress.

### What is a DAG?

**DAG** = Directed Acyclic Graph

**Translation**: A flowchart where:
- **Directed**: Arrows show task order
- **Acyclic**: No loops (can't go back in time)
- **Graph**: Tasks connected by dependencies

**Example**:
```
    ┌─────────┐
    │  Start  │
    └────┬────┘
         │
         ▼
    ┌─────────┐
    │ Ingest  │
    └────┬────┘
         │
         ▼
    ┌─────────┐
    │  Clean  │
    └────┬────┘
         │
         ▼
    ┌─────────┐
    │  Train  │
    └────┬────┘
         │
         ▼
    ┌─────────┐
    │   End   │
    └─────────┘
```

### Our 5 DAGs

#### 1. slidex_ingestion

**Purpose**: Load and clean raw CSV data from simulations.

**Schedule**: Manual (triggered by user)

**Tasks**:
```
Start
  ↓
Ingest CSV Files
  ├─ Discover files in /data/raw/
  ├─ Detect ISA from filename
  ├─ Parse and convert to Parquet
  └─ Upload to MinIO
  ↓
Validate Data Quality
  ├─ Check schema (required columns present)
  ├─ Check completeness (% non-null)
  ├─ Check value ranges
  └─ Generate quality report
  ↓
Clean Data
  ├─ Normalize column names
  ├─ Handle missing values
  ├─ Remove duplicates
  ├─ Remove outliers
  └─ Save to MinIO (cleaned/)
  ↓
End
```

**Input**: CSV files in `/data/raw/`
**Output**: Cleaned Parquet files in MinIO (`slidex/cleaned/`)

**Trigger**:
```bash
# Airflow UI: Click "Trigger DAG"
# or CLI:
airflow dags trigger slidex_ingestion --conf '{"isa": "arm"}'
```

#### 2. slidex_feature_engineering

**Purpose**: Compute derived features and split data.

**Schedule**: Manual

**Tasks**:
```
Start
  ↓
Load Cleaned Data
  ├─ Fetch from MinIO (cleaned/)
  └─ Load into DataFrame
  ↓
Compute Derived Features
  ├─ Halstead metrics
  ├─ Complexity ratios
  ├─ Operator aggregates
  ├─ Control flow features
  └─ Type features
  ↓
Select Features
  ├─ Correlation-based ranking
  ├─ Random Forest importance
  ├─ Mutual Information
  └─ Combined selection
  ↓
Prune Correlated Features
  ├─ Compute pairwise correlations
  └─ Remove features with corr > 0.95
  ↓
(Optional) Apply PCA
  ├─ Standardize features
  ├─ Fit PCA (95% variance)
  └─ Transform data
  ↓
Split Data
  ├─ Train: 70%
  ├─ Val:   15%
  └─ Test:  15%
  ↓
Save Splits
  └─ Upload to MinIO (splits/)
  ↓
End
```

**Input**: Cleaned Parquet from MinIO
**Output**: Train/val/test splits in MinIO (`slidex/splits/`)

#### 3. slidex_training

**Purpose**: Train machine learning models (single-target).

**Schedule**: Manual

**Tasks**:
```
Start
  ↓
Load Splits
  ├─ Fetch train.parquet
  └─ Fetch val.parquet
  ↓
Train All Targets ← KEY TASK
  For each target in get_targets_for_isa(isa):
    │
    ├─ Split features from target
    │  ├─ Exclude ALL target columns from features
    │  └─ Extract single target column
    │
    ├─ Train All Models
    │  For each of 35+ model types:
    │    ├─ Initialize model
    │    ├─ Fit on training data
    │    ├─ Predict on validation data
    │    ├─ Compute metrics (MAE, RMSE, R²)
    │    ├─ Run cross-validation (5 folds)
    │    └─ Log to MLflow
    │
    ├─ Select Best Model
    │  ├─ Rank by MAE (lowest first)
    │  └─ Pick top model
    │
    └─ Register Model
       ├─ Name: slidex-{isa}-{target}
       ├─ Version: auto-incremented
       ├─ Stage: None
       └─ Metadata: metrics, algorithm, timestamp
  ↓
Compare Models
  ├─ Aggregate results across targets
  └─ Generate comparison table
  ↓
End
```

**Input**: Train/val splits from MinIO
**Output**: Registered models in MLflow

**Trigger**:
```bash
# Train single target
airflow dags trigger slidex_training --conf '{"isa": "arm", "target": "clockCycles"}'

# Train ALL targets (default)
airflow dags trigger slidex_training --conf '{"isa": "arm"}'
```

**Duration**: 30 minutes to 2 hours (depends on data size and number of models)

#### 4. slidex_evaluation

**Purpose**: Evaluate production models on test data.

**Schedule**: Weekly (every Sunday at 2 AM)

**Tasks**:
```
Start
  ↓
Load Test Data
  └─ Fetch test.parquet from MinIO
  ↓
Evaluate All Targets ← KEY TASK
  For each target in get_targets_for_isa(isa):
    │
    ├─ Load Production Model
    │  └─ Fetch from MLflow (Stage: Production)
    │
    ├─ Split features from target
    │
    ├─ Generate Predictions
    │  └─ model.predict(X_test)
    │
    ├─ Compute Metrics
    │  ├─ MAE, RMSE, R², MAPE
    │  └─ Compare to baseline
    │
    └─ Store Results
       └─ Save to PostgreSQL (evaluation_runs table)
  ↓
Check Regression
  ├─ Compare current MAE to baseline
  ├─ If MAE increased > 10% → Flag regression
  └─ Generate alerts
  ↓
Branch: Regression Detected?
  ├─ Yes → Alert Regression
  │   ├─ Log critical alert
  │   ├─ Send notification
  │   └─ Create issue ticket
  │
  └─ No → Generate Report
      ├─ Create HTML report
      ├─ Include plots (actual vs predicted)
      └─ Save to MinIO (artifacts/)
  ↓
Ground Truth Evaluation (Optional)
  ├─ Load ground truth data
  ├─ Compare predictions to actual hardware
  └─ Compute discrepancy metrics
  ↓
End
```

**Input**: Test splits from MinIO + production models from MLflow
**Output**: Evaluation reports in MinIO + metrics in PostgreSQL

**Monitoring**: Automatically runs weekly to catch performance degradation

#### 5. slidex_full_pipeline

**Purpose**: Orchestrate the complete end-to-end pipeline.

**Schedule**: Manual

**Tasks**:
```
Start
  ↓
Validate Parameters
  ├─ Check ISA is valid
  ├─ Check source_path exists
  └─ Check target (optional)
  ↓
Trigger Ingestion DAG
  ├─ Pass params: isa, source_path, version
  └─ Wait for completion
  ↓
Trigger Feature Engineering DAG
  ├─ Pass params: isa, version
  └─ Wait for completion
  ↓
Trigger Training DAG
  ├─ Pass params: isa, target (None = all targets)
  └─ Wait for completion
  ↓
Trigger Evaluation DAG
  ├─ Pass params: isa, target (None = all targets)
  └─ Wait for completion
  ↓
Generate Summary
  ├─ Count models trained
  ├─ List model names
  ├─ Aggregate metrics
  └─ Display summary
  ↓
End
```

**Input**: Source CSV files + configuration
**Output**: Fully trained and evaluated models

**Trigger**:
```bash
# Train all targets for ARM
airflow dags trigger slidex_full_pipeline --conf '{
  "source_path": "/data/raw",
  "isa": "arm",
  "target": null
}'

# Train single target for ARM
airflow dags trigger slidex_full_pipeline --conf '{
  "source_path": "/data/raw",
  "isa": "arm",
  "target": "clockCycles"
}'
```

**Duration**: 1-3 hours (full end-to-end)

---

### Airflow UI

Access at: http://localhost:8081
Credentials: airflow / airflow

**Main Views**:

1. **DAGs View**: List all DAGs, trigger, pause, delete
2. **Graph View**: Visualize task dependencies
3. **Tree View**: See task execution history
4. **Gantt Chart**: Visualize task durations
5. **Logs**: View task logs for debugging

**Example Workflow**:
```
1. Open Airflow UI
2. Navigate to "DAGs" tab
3. Find "slidex_full_pipeline"
4. Click "Trigger DAG" button
5. Enter configuration JSON:
   {
     "source_path": "/data/raw",
     "isa": "arm"
   }
6. Click "Trigger"
7. Monitor progress in "Tree View"
8. Check logs if any task fails
```

---

## 9. Using the System

### Quick Start

#### 1. Start All Services

```bash
# Clone repository
git clone <repo-url> slidex-mlops
cd slidex-mlops

# Build Docker images
make build

# Start all services (Airflow, MLflow, MinIO, etc.)
make up

# Verify services are running
make health

# Show service URLs
make urls
```

**Output**:
```
Services Started:
✓ PostgreSQL    http://localhost:5432
✓ MinIO         http://localhost:9001 (admin: minioadmin/minioadmin)
✓ Redis         http://localhost:6379
✓ MLflow        http://localhost:5000
✓ Airflow       http://localhost:8081 (admin: airflow/airflow)
✓ FastAPI       http://localhost:8000/docs
✓ Feast         http://localhost:6566
```

#### 2. Run SLIDE-x Simulation

```bash
# Generates CSV files in /data/raw/
make simulate
```

This launches the `hepsycode/slide-x:1.0` container and runs simulations.

**Output**: CSV files in `data/raw/` directory

#### 3. Run ML Pipeline

**Option A: Full Pipeline (All Targets)**

```bash
# Trains ALL 5 targets for ARM (5 models)
make slidex-ml-pipeline ISA=arm
```

**Option B: Full Pipeline (Single Target)**

```bash
# Trains only clockCycles for ARM (1 model)
make slidex-ml-pipeline ISA=arm TARGET=clockCycles
```

**Option C: Step-by-Step**

```bash
# 1. Ingest data
make slidex-ml CMD="ingest /app/data/raw --isa arm"

# 2. Validate quality
make slidex-ml CMD="validate arm"

# 3. Clean data
make slidex-ml CMD="clean arm"

# 4. Engineer features
make slidex-ml CMD="engineer arm"

# 5. Split data
make slidex-ml CMD="split arm"

# 6. Train models (all targets)
make slidex-ml CMD="train-all arm"

# 7. Evaluate models (all targets)
make slidex-ml CMD="evaluate-all arm"
```

### Common Commands

#### Training Commands

```bash
# Train single target
slidex-ml train arm --target clockCycles

# Train all targets for an ISA
slidex-ml train-all arm

# Train specific model type
slidex-ml train arm --target clockCycles --model xgboost

# Train for different ISA
slidex-ml train riscv --target text
```

#### Evaluation Commands

```bash
# Evaluate single target
slidex-ml evaluate arm --target clockCycles

# Evaluate all targets for an ISA
slidex-ml evaluate-all arm

# Evaluate specific version
slidex-ml evaluate arm --target clockCycles --version 3
```

#### Model Management Commands

```bash
# List all registered models
slidex-ml list-models

# List available targets for an ISA
slidex-ml list-targets arm

# Promote model to staging
slidex-ml promote arm --target clockCycles 3 --stage Staging

# Promote model to production
slidex-ml promote arm --target clockCycles 3 --stage Production
```

#### Inference Commands

```bash
# Generate predictions
slidex-ml predict arm --target clockCycles /path/to/input.csv

# Output:
# Predictions for arm/clockCycles (1000 samples):
#   Sample 1: 1234.56
#   Sample 2: 987.34
#   ...
```

#### Data Management Commands

```bash
# List datasets
slidex-ml list-datasets

# List datasets for specific ISA
slidex-ml list-datasets --isa arm

# Clean data
slidex-ml clean arm --threshold 3.0
```

### Common Workflows

#### Workflow 1: New ISA Dataset

You have new simulation data for ARM:

```bash
# 1. Ingest
slidex-ml ingest /data/raw --isa arm

# 2. Validate
slidex-ml validate arm

# 3. Clean
slidex-ml clean arm

# 4. Engineer features
slidex-ml engineer arm

# 5. Split data
slidex-ml split arm

# 6. Train all targets (5 models)
slidex-ml train-all arm

# 7. Evaluate all models
slidex-ml evaluate-all arm

# 8. Promote best models
slidex-ml promote arm --target text 1 --stage Production
slidex-ml promote arm --target data 1 --stage Production
slidex-ml promote arm --target bss 1 --stage Production
slidex-ml promote arm --target clockCycles 1 --stage Production
slidex-ml promote arm --target assemblyInstr 1 --stage Production
```

#### Workflow 2: Retrain Single Target

The clockCycles model for ARM needs retraining:

```bash
# 1. Train with new data
slidex-ml train arm --target clockCycles

# 2. Evaluate new model
slidex-ml evaluate arm --target clockCycles

# 3. If better, promote
slidex-ml promote arm --target clockCycles 4 --stage Production
```

#### Workflow 3: Compare Multiple ISAs

Train and compare all SW ISAs:

```bash
# Train all SW ISAs (25 models total)
for isa in arm atmega leon3 riscv thumb; do
  slidex-ml train-all $isa
done

# Evaluate all
for isa in arm atmega leon3 riscv thumb; do
  slidex-ml evaluate-all $isa
done

# View results in MLflow UI
open http://localhost:5000
```

#### Workflow 4: Quick Prediction

Use a trained model for inference:

```bash
# Prepare input CSV (same features as training)
# features.csv:
# SLOC,Cyclomatic_Complexity,Total_Operators,...
# 100,5,250,...

# Generate prediction
slidex-ml predict arm --target clockCycles features.csv

# Output:
# Prediction: 1234.56 cycles
```

---

## 10. Services & Components

### Detailed Service Descriptions

#### 1. SLIDE-x Simulator

**Location**: `repos/SLIDE-x/` (Docker image: `hepsycode/slide-x:1.0`)

**What it does**:
- Compiles embedded C code for multiple ISAs
- Runs cycle-accurate hardware/software simulations
- Extracts performance metrics (Halstead, complexity, resource usage)
- Exports results to CSV files

**Input**:
- C source files (`.c`, `.h`)
- Build configuration (ISA, optimization level, board)

**Output**:
- CSV files with ~180-190 columns per ISA

**Configuration**:
```bash
# Environment variables
ISA=arm              # Target architecture
OPT_FLAG=-O2         # Optimization level (-O0, -O1, -O2, -O3)
BOARD=qemu_vexpress  # Target board
```

**DO NOT MODIFY**: This is an external tool, treat as black box

---

#### 2. MinIO (Object Storage)

**Location**: Docker container (`minio/minio:latest`)
**URL**: http://localhost:9001
**Credentials**: minioadmin / minioadmin

**What it does**:
- Provides S3-compatible object storage
- Stores large files (Parquet datasets, model artifacts)
- Organizes data in buckets (like folders)

**Bucket Structure**:
```
slidex/
├── raw/         (200 MB - 2 GB per ISA)
├── cleaned/     (150 MB - 1.5 GB per ISA)
├── features/    (180 MB - 1.8 GB per ISA)
├── splits/      (train: 120 MB, val: 25 MB, test: 25 MB per ISA)
└── artifacts/   (plots, reports: 10-50 MB)
```

**API**:
- S3-compatible (use boto3 Python library)
- REST API for uploads/downloads

**Retention Policy**:
- Raw data: Kept forever (source of truth)
- Intermediate data: Kept for 30 days
- Artifacts: Kept forever

---

#### 3. PostgreSQL (Database)

**Location**: Docker container (`postgres:16`)
**URL**: localhost:5432
**Database**: `slidex`
**Credentials**: mlops / mlops

**What it does**:
- Stores structured metadata
- Tracks data lineage
- Maintains experiment history

**Tables**:

```sql
-- Data splits tracking
CREATE TABLE data_splits (
    id SERIAL PRIMARY KEY,
    isa VARCHAR(20) NOT NULL,
    version VARCHAR(50),
    split_type VARCHAR(10), -- 'train', 'val', 'test'
    num_rows INTEGER,
    num_features INTEGER,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Model versions
CREATE TABLE model_versions (
    id SERIAL PRIMARY KEY,
    model_name VARCHAR(100) NOT NULL, -- e.g., 'slidex-arm-clockCycles'
    version INTEGER NOT NULL,
    stage VARCHAR(20), -- 'None', 'Staging', 'Production'
    algorithm VARCHAR(50),
    mae FLOAT,
    rmse FLOAT,
    r2 FLOAT,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Feature registry
CREATE TABLE feature_registry (
    id SERIAL PRIMARY KEY,
    feature_name VARCHAR(100) NOT NULL,
    description TEXT,
    data_type VARCHAR(20),
    isa VARCHAR(20),
    category VARCHAR(50) -- 'halstead', 'complexity', 'operator', etc.
);

-- Evaluation runs
CREATE TABLE evaluation_runs (
    id SERIAL PRIMARY KEY,
    model_name VARCHAR(100) NOT NULL,
    version INTEGER NOT NULL,
    test_mae FLOAT,
    test_rmse FLOAT,
    test_r2 FLOAT,
    baseline_mae FLOAT,
    regression_detected BOOLEAN,
    evaluated_at TIMESTAMP DEFAULT NOW()
);

-- Drift reports
CREATE TABLE drift_reports (
    id SERIAL PRIMARY KEY,
    model_name VARCHAR(100) NOT NULL,
    drift_detected BOOLEAN,
    severity VARCHAR(20), -- 'low', 'medium', 'high'
    features_drifted TEXT[], -- Array of feature names
    created_at TIMESTAMP DEFAULT NOW()
);
```

**Access**:
```bash
# Connect via CLI
make db-shell

# Or via psql
psql -h localhost -U mlops -d slidex
```

---

#### 4. Redis (Cache)

**Location**: Docker container (`redis:7-alpine`)
**URL**: localhost:6379

**What it does**:
- In-memory key-value store (super fast!)
- Caches feature vectors for inference
- Caches prediction results
- Stores Feast online feature store

**Data Structure**:
```
Key: features:arm:12345
Value: <binary serialized feature vector>
TTL: 3600 seconds (1 hour)

Key: predictions:sha256(input)
Value: {"prediction": 1234.56, "model": "...", "timestamp": "..."}
TTL: 1800 seconds (30 minutes)

Key: model:arm:clockCycles:meta
Value: {"version": 3, "loaded_at": "...", "algorithm": "LightGBM"}
TTL: None (persistent)
```

**Performance**:
- Latency: <1ms for cache hits
- Throughput: 100,000+ ops/sec

---

#### 5. MLflow (Model Registry & Tracking)

**Location**: Docker container (custom build)
**URL**: http://localhost:5000

**What it does**:
- Tracks ML experiments (params, metrics, artifacts)
- Manages model versions and stages
- Provides model serving API

**Components**:

1. **Tracking Server**
   - Logs experiments, runs, metrics
   - Backend: PostgreSQL
   - Artifact storage: MinIO (S3)

2. **Model Registry**
   - Centralized model repository
   - Version control for models
   - Stage management (None, Staging, Production)

3. **Model Serving** (optional)
   - REST API for model inference
   - Supports batch predictions

**UI Features**:
- Compare experiment runs
- Visualize metrics over time
- Download model artifacts
- Promote/demote models

---

#### 6. Feast (Feature Store)

**Location**: Docker container (`feastdev/feature-server:0.39.1`)
**URL**: http://localhost:6566

**What it does**:
- Manages feature definitions
- Ensures consistency between training and serving
- Provides online and offline feature stores

**Architecture**:
```
Online Store (Redis)
├─ Purpose: Real-time feature serving for inference
├─ Latency: <10ms
└─ Data: Latest feature values

Offline Store (Parquet files)
├─ Purpose: Historical features for training
├─ Latency: Seconds to minutes
└─ Data: Full historical feature values
```

**Feature Definitions** (`feature_store/`):
```python
# entities.py
from feast import Entity

isa_entity = Entity(
    name="isa",
    description="Instruction Set Architecture",
    value_type=ValueType.STRING,
)

# feature_views.py
from feast import FeatureView, Field
from feast.types import Float64

halstead_features = FeatureView(
    name="halstead_features",
    entities=[isa_entity],
    schema=[
        Field(name="Total_Operators", dtype=Float64),
        Field(name="Total_Operands", dtype=Float64),
        Field(name="Volume", dtype=Float64),
        ...
    ],
)
```

---

#### 7. Airflow (Orchestrator)

**Location**: Docker container (custom build)
**URL**: http://localhost:8081
**Credentials**: airflow / airflow

**What it does**:
- Schedules and monitors workflows
- Handles task dependencies
- Retries on failure
- Sends alerts

**Components**:

1. **Scheduler**: Determines which tasks to run and when
2. **Executor**: Runs tasks (LocalExecutor for single machine)
3. **Webserver**: Provides UI
4. **Database**: PostgreSQL (metadata)

**DAG Storage**: `orchestration/airflow/dags/`

**Configuration**: `airflow.cfg` (environment variables)

---

#### 8. FastAPI (REST API)

**Location**: Docker container (custom build)
**URL**: http://localhost:8000/docs

**What it does**:
- Provides REST API for external integrations
- Serves predictions
- Returns model metadata
- Lists available models and datasets

**Endpoints**:

```bash
# Health check
GET /health

# List models
GET /api/v1/models/list

# Get production model for ISA
GET /api/v1/models/{isa}/production

# Single prediction
POST /api/v1/predict/single
Body: {
  "isa": "arm",
  "target": "clockCycles",
  "features": { ... }
}

# Batch predictions
POST /api/v1/predict/batch
Body: {
  "isa": "arm",
  "target": "clockCycles",
  "features": [ {...}, {...}, ... ]
}

# List datasets
GET /api/v1/data/splits?isa=arm

# Feature registry
GET /api/v1/features/registry?isa=arm

# Drift history
GET /api/v1/monitoring/drift/history?model=slidex-arm-clockCycles
```

**Interactive Docs**: http://localhost:8000/docs (Swagger UI)

---

#### 9. SLIDE-x-ML Services

**Location**: `repos/SLIDE-x-ML/services/`

These are Python modules that implement the ML pipeline logic:

##### A. Ingestion Service

**Module**: `services.ingestion`
**Main Classes**: `DataLoader`, `CSVParser`

**Responsibilities**:
- Parse CSV files
- Auto-detect ISA from filename
- Convert to Parquet
- Upload to MinIO
- Track ingestion in PostgreSQL

##### B. Validation Service

**Module**: `services.validation`
**Main Classes**: `DataCleaner`, `QualityChecker`

**Responsibilities**:
- Normalize column names
- Handle missing values
- Remove duplicates and outliers
- Coerce data types
- Run quality checks (schema, completeness, validity)
- Generate quality reports

##### C. Feature Engineering Service

**Module**: `services.feature_engineering`
**Main Classes**: `FeatureEngineer`, `FeatureSelector`, `DataSplitter`

**Responsibilities**:
- Compute derived features
- Select important features (correlation, RF, MI)
- Prune correlated features
- Apply PCA (optional)
- Split data (train/val/test)

##### D. Training Service

**Module**: `services.training`
**Main Classes**: `AutoMLTrainer`, `ModelRegistry`

**Responsibilities**:
- Train 35+ regression models
- Evaluate on validation data
- Run cross-validation
- Select best model
- Register in MLflow
- Manage model versions and stages

##### E. Evaluation Service

**Module**: `services.evaluation`
**Main Classes**: `ModelEvaluator`

**Responsibilities**:
- Load test data
- Load production models
- Generate predictions
- Compute metrics (MAE, RMSE, R², MAPE)
- Compare to baselines
- Detect performance regression
- Evaluate against ground truth

##### F. Inference Service

**Module**: `services.inference`
**Main Classes**: `ModelPredictor`, `PredictionCache`

**Responsibilities**:
- Load models from MLflow
- Cache predictions in Redis
- Serve predictions via API or CLI
- Handle batch inference

---

### How Services Communicate

```
CLI Command
    ↓
Invokes Service (e.g., AutoMLTrainer)
    ↓
Service reads from MinIO (data)
Service writes to MinIO (results)
Service logs to MLflow (experiments)
Service writes to PostgreSQL (metadata)
Service caches to Redis (if applicable)
    ↓
Returns result to CLI
    ↓
Displays to user
```

**Example Flow**: `slidex-ml train arm --target clockCycles`

```
1. CLI parses command
   ↓
2. Calls AutoMLTrainer.train_all_models()
   ↓
3. Trainer loads data from MinIO
   GET slidex/splits/arm/dataset_arm_O0_train.parquet
   ↓
4. Trainer splits features from target
   Features: [all columns except targets]
   Target: clockCycles
   ↓
5. Trainer trains 35+ models
   For each model:
     - Fit on training data
     - Predict on validation data
     - Compute metrics
     - Log to MLflow
   ↓
6. Trainer selects best model (lowest MAE)
   ↓
7. Trainer registers model in MLflow
   Name: slidex-arm-clockCycles
   Version: 3
   Stage: None
   ↓
8. Trainer writes metadata to PostgreSQL
   INSERT INTO model_versions (...)
   ↓
9. Trainer returns results to CLI
   ↓
10. CLI displays summary:
    Best model: LightGBM (MAE=35.7, R²=0.95)
    Registered as: slidex-arm-clockCycles (version 3)
```

---

## Summary

This document covered:

1. **Project Purpose**: Automate ML model training for embedded system performance prediction
2. **Single-Target Architecture**: One model per ISA per target (34 models total)
3. **System Components**: 9 services working together (MinIO, PostgreSQL, Redis, MLflow, Feast, Airflow, FastAPI, CLI, SLIDE-x)
4. **Data Flow**: 9-stage pipeline from simulation to prediction
5. **Storage**: Organized data in MinIO, metadata in PostgreSQL, cache in Redis
6. **ISAs**: 6 architectures (5 SW with 5 targets each, 1 HW with 9 targets)
7. **Models**: 35+ regression algorithms across 12 categories
8. **Orchestration**: 5 Airflow DAGs for automation
9. **Usage**: Commands for training, evaluation, inference
10. **Services**: Detailed responsibilities of each component

**Next Steps**:
1. Run `make up` to start all services
2. Run `make simulate` to generate data
3. Run `make slidex-ml-pipeline ISA=arm` to train models
4. Explore MLflow UI to see results
5. Use trained models for predictions

**Questions?** Check the README.md or CLAUDE.md for quick reference, or reach out to the development team.

---

**End of Document** 🚀
