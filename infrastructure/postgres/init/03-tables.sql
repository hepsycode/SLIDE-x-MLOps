-- Connect to slidex database
\c slidex;

-- =============================================================================
-- DATA SCHEMA: Tracks datasets, splits, and ground truth
-- =============================================================================

-- ISA enum type
DO $$ BEGIN
    CREATE TYPE data.isa_type AS ENUM (
        'arm', 'atmega', 'leon3', 'riscv', 'thumb', 'artix7'
    );
EXCEPTION
    WHEN duplicate_object THEN NULL;
END $$;

-- Split type enum
DO $$ BEGIN
    CREATE TYPE data.split_type AS ENUM ('train', 'val', 'test');
EXCEPTION
    WHEN duplicate_object THEN NULL;
END $$;

-- Raw data ingestion tracking
CREATE TABLE IF NOT EXISTS data.ingestion_runs (
    id SERIAL PRIMARY KEY,
    run_id UUID DEFAULT gen_random_uuid(),
    isa data.isa_type NOT NULL,
    source_path TEXT NOT NULL,
    minio_path TEXT NOT NULL,
    file_count INTEGER NOT NULL DEFAULT 0,
    total_rows INTEGER NOT NULL DEFAULT 0,
    ingested_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    metadata JSONB DEFAULT '{}'::jsonb
);

-- Dataset splits registry
CREATE TABLE IF NOT EXISTS data.splits (
    id SERIAL PRIMARY KEY,
    isa data.isa_type NOT NULL,
    version VARCHAR(50) NOT NULL,
    split_type data.split_type NOT NULL,
    minio_path TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    column_count INTEGER NOT NULL,
    hash_sha256 VARCHAR(64),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    metadata JSONB DEFAULT '{}'::jsonb,
    UNIQUE(isa, version, split_type)
);

-- Ground truth registry
CREATE TABLE IF NOT EXISTS data.ground_truth (
    id SERIAL PRIMARY KEY,
    isa data.isa_type NOT NULL,
    version VARCHAR(50) NOT NULL,
    minio_path TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    metadata JSONB DEFAULT '{}'::jsonb,
    UNIQUE(isa, version)
);

-- =============================================================================
-- FEATURES SCHEMA: Tracks feature metadata and selection
-- =============================================================================

-- Feature category enum
DO $$ BEGIN
    CREATE TYPE features.category_type AS ENUM ('sw', 'hw', 'derived');
EXCEPTION
    WHEN duplicate_object THEN NULL;
END $$;

-- Feature registry
CREATE TABLE IF NOT EXISTS features.registry (
    id SERIAL PRIMARY KEY,
    isa data.isa_type NOT NULL,
    feature_name VARCHAR(100) NOT NULL,
    category features.category_type NOT NULL DEFAULT 'sw',
    description TEXT,
    dtype VARCHAR(20) DEFAULT 'float64',
    importance_score FLOAT,
    selected BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    UNIQUE(isa, feature_name)
);

-- Feature selection runs (for reproducibility)
CREATE TABLE IF NOT EXISTS features.selection_runs (
    id SERIAL PRIMARY KEY,
    isa data.isa_type NOT NULL,
    method VARCHAR(50) NOT NULL,  -- e.g., 'importance', 'correlation', 'manual'
    selected_features TEXT[] NOT NULL,
    threshold FLOAT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    metadata JSONB DEFAULT '{}'::jsonb
);

-- =============================================================================
-- EXPERIMENTS SCHEMA: Supplements MLflow tracking
-- =============================================================================

-- Target type enum
DO $$ BEGIN
    CREATE TYPE experiments.target_type AS ENUM (
        'clock_cycles', 'execution_time', 'power', 'area'
    );
EXCEPTION
    WHEN duplicate_object THEN NULL;
END $$;

-- Model type enum
DO $$ BEGIN
    CREATE TYPE experiments.model_type AS ENUM (
        'random_forest', 'xgboost', 'lightgbm', 'linear_regression',
        'svr', 'knn', 'gradient_boosting', 'neural_network'
    );
EXCEPTION
    WHEN duplicate_object THEN NULL;
END $$;

-- Training runs (linked to MLflow)
CREATE TABLE IF NOT EXISTS experiments.runs (
    id SERIAL PRIMARY KEY,
    mlflow_run_id VARCHAR(64) NOT NULL UNIQUE,
    isa data.isa_type NOT NULL,
    model_type experiments.model_type NOT NULL,
    targets experiments.target_type[] NOT NULL,
    split_version VARCHAR(50) NOT NULL,
    hyperparameters JSONB DEFAULT '{}'::jsonb,
    metrics JSONB DEFAULT '{}'::jsonb,
    feature_count INTEGER,
    train_samples INTEGER,
    test_samples INTEGER,
    training_duration_seconds FLOAT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Model versions (linked to MLflow model registry)
CREATE TABLE IF NOT EXISTS experiments.model_versions (
    id SERIAL PRIMARY KEY,
    mlflow_model_version INTEGER NOT NULL,
    mlflow_run_id VARCHAR(64) NOT NULL REFERENCES experiments.runs(mlflow_run_id),
    isa data.isa_type NOT NULL,
    stage VARCHAR(20) DEFAULT 'None',  -- None, Staging, Production, Archived
    promoted_at TIMESTAMP WITH TIME ZONE,
    metrics_at_promotion JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    UNIQUE(isa, mlflow_model_version)
);

-- =============================================================================
-- MONITORING SCHEMA: Tracks drift and quality checks
-- =============================================================================

-- Drift detection runs
CREATE TABLE IF NOT EXISTS monitoring.drift_runs (
    id SERIAL PRIMARY KEY,
    isa data.isa_type NOT NULL,
    reference_version VARCHAR(50) NOT NULL,
    current_version VARCHAR(50) NOT NULL,
    drift_share FLOAT NOT NULL,
    drifted_columns INTEGER NOT NULL,
    total_columns INTEGER NOT NULL,
    drift_detected BOOLEAN NOT NULL,
    should_retrain BOOLEAN NOT NULL,
    report_path TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    metadata JSONB DEFAULT '{}'::jsonb
);

-- Data quality checks
CREATE TABLE IF NOT EXISTS monitoring.quality_checks (
    id SERIAL PRIMARY KEY,
    isa data.isa_type NOT NULL,
    version VARCHAR(50) NOT NULL,
    check_type VARCHAR(50) NOT NULL,  -- e.g., 'missing_values', 'duplicates', 'outliers'
    passed BOOLEAN NOT NULL,
    details JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- =============================================================================
-- INDEXES
-- =============================================================================

CREATE INDEX IF NOT EXISTS idx_splits_isa_version ON data.splits(isa, version);
CREATE INDEX IF NOT EXISTS idx_ground_truth_isa ON data.ground_truth(isa);
CREATE INDEX IF NOT EXISTS idx_features_isa ON features.registry(isa);
CREATE INDEX IF NOT EXISTS idx_features_selected ON features.registry(isa, selected) WHERE selected = TRUE;
CREATE INDEX IF NOT EXISTS idx_runs_isa ON experiments.runs(isa);
CREATE INDEX IF NOT EXISTS idx_runs_mlflow ON experiments.runs(mlflow_run_id);
CREATE INDEX IF NOT EXISTS idx_drift_isa ON monitoring.drift_runs(isa);
