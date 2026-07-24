"""SLIDE-x MLOps CLI - Command line interface."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import typer

from slidex.config import get_settings, ISA, ModelType, TargetType

app = typer.Typer(
    name="slidex",
    help="SLIDE-x MLOps CLI - Production-grade ML pipeline for embedded systems",
    add_completion=False,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# =============================================================================
# Data Commands
# =============================================================================

@app.command("ingest")
def ingest_data(
    source_dir: Path = typer.Option(..., "--source", "-s", help="Source directory with CSV files"),
    version: Optional[str] = typer.Option(None, "--version", "-v", help="Version tag"),
    upload: bool = typer.Option(True, "--upload/--no-upload", help="Upload to MinIO"),
):
    """Ingest raw data from SLIDE-x simulation outputs."""
    from slidex.data import DataIngestion

    ingestion = DataIngestion()
    results = ingestion.ingest_from_local(
        source_dir=source_dir,
        version=version,
        upload_to_minio=upload,
    )

    for isa, info in results.items():
        typer.echo(f"  {isa.value}: {info['row_count']} rows from {info['file_count']} files")


@app.command("ingest-gt")
def ingest_ground_truth(
    gt_dir: Path = typer.Option(..., "--gt-dir", help="Ground truth directory"),
    version: Optional[str] = typer.Option(None, "--version", "-v", help="Version tag"),
):
    """Ingest ground truth files."""
    from slidex.data import DataIngestion

    ingestion = DataIngestion()
    results = ingestion.ingest_ground_truth(gt_dir=gt_dir, version=version)

    for isa, info in results.items():
        typer.echo(f"  {isa.value}: {info['row_count']} GT rows")


@app.command("clean")
def clean_data(
    isa: str = typer.Option(..., "--isa", help="ISA type (arm, atmega, leon3, riscv, thumb, artix7)"),
    version: str = typer.Option(..., "--version", "-v", help="Data version"),
    output_version: Optional[str] = typer.Option(None, "--output-version", help="Output version tag"),
):
    """Clean and preprocess data for an ISA."""
    from slidex.data import DataCleaner, MinioLoader
    from slidex.config import ISA as ISAEnum

    isa_enum = ISAEnum(isa.lower())
    settings = get_settings()
    minio = MinioLoader(settings)
    cleaner = DataCleaner(settings)

    # Load raw data
    path = f"{isa_enum.value}/{version}/raw_data.parquet"
    df = minio.download_dataframe(settings.minio.bucket_raw, path, format="parquet")

    # Clean
    cleaned_df, metadata = cleaner.clean_dataset(df, isa_enum)

    # Save
    output_version = output_version or version
    minio.upload_dataframe(
        df=cleaned_df,
        bucket=settings.minio.bucket_cleaned,
        path=f"{isa_enum.value}/{output_version}/cleaned.parquet",
        format="parquet",
    )

    typer.echo(f"Cleaned {isa}: {metadata['original_rows']} -> {metadata['final_rows']} rows")


@app.command("split")
def split_data(
    isa: str = typer.Option(..., "--isa", help="ISA type"),
    version: str = typer.Option(..., "--version", "-v", help="Data version to split"),
    test_size: float = typer.Option(0.2, "--test-size", help="Test set proportion"),
    val_size: float = typer.Option(0.1, "--val-size", help="Validation set proportion"),
):
    """Split data into train/val/test sets."""
    from slidex.data import DataSplitter, MinioLoader
    from slidex.config import ISA as ISAEnum

    isa_enum = ISAEnum(isa.lower())
    settings = get_settings()
    minio = MinioLoader(settings)
    splitter = DataSplitter(settings)

    # Load cleaned data
    path = f"{isa_enum.value}/{version}/cleaned.parquet"
    df = minio.download_dataframe(settings.minio.bucket_cleaned, path, format="parquet")

    # Split
    result = splitter.split_and_save(
        df=df,
        isa=isa_enum,
        version=version,
        test_size=test_size,
        val_size=val_size,
    )

    typer.echo(f"Split {isa}: train={result.train_rows}, val={result.val_rows}, test={result.test_rows}")


# =============================================================================
# Feature Commands
# =============================================================================

@app.command("engineer-features")
def engineer_features(
    isa: str = typer.Option(..., "--isa", help="ISA type"),
    version: str = typer.Option(..., "--version", "-v", help="Data version"),
    normalize: bool = typer.Option(False, "--normalize/--no-normalize", help="Normalize features"),
):
    """Engineer features for an ISA."""
    from slidex.features import FeatureEngineer
    from slidex.data import MinioLoader
    from slidex.config import ISA as ISAEnum

    isa_enum = ISAEnum(isa.lower())
    settings = get_settings()
    minio = MinioLoader(settings)
    engineer = FeatureEngineer(settings)

    # Load cleaned data
    path = f"{isa_enum.value}/{version}/cleaned.parquet"
    df = minio.download_dataframe(settings.minio.bucket_cleaned, path, format="parquet")

    # Engineer features
    engineered_df, metadata = engineer.engineer_features(
        df=df,
        isa=isa_enum,
        version=version,
        normalize=normalize,
    )

    typer.echo(f"Engineered {metadata['num_features']} features for {isa}")


@app.command("select-features")
def select_features(
    isa: str = typer.Option(..., "--isa", help="ISA type"),
    version: str = typer.Option(..., "--version", "-v", help="Data version"),
    method: str = typer.Option("rf", "--method", help="Selection method (rf, mi, correlation)"),
    threshold: float = typer.Option(0.01, "--threshold", help="Importance threshold"),
):
    """Select features based on importance."""
    from slidex.features import FeatureSelector
    from slidex.data import MinioLoader
    from slidex.config import ISA as ISAEnum

    isa_enum = ISAEnum(isa.lower())
    settings = get_settings()
    minio = MinioLoader(settings)
    selector = FeatureSelector(settings)

    # Load features
    path = f"{isa_enum.value}/{version}/features.parquet"
    df = minio.download_dataframe(settings.minio.bucket_features, path, format="parquet")

    # Select features
    targets = [TargetType.CLOCK_CYCLES, TargetType.EXECUTION_TIME, TargetType.POWER, TargetType.AREA]
    results = selector.select_features(
        df=df,
        isa=isa_enum,
        targets=targets,
        method=method,
        threshold=threshold,
    )

    for target, features in results.items():
        typer.echo(f"  {target.value}: {len(features)} features selected")


@app.command("feast-apply")
def feast_apply():
    """Apply Feast feature definitions."""
    import subprocess

    settings = get_settings()
    feast_path = Path(settings.feast.repo_path)

    result = subprocess.run(
        ["feast", "apply"],
        cwd=feast_path,
        capture_output=True,
        text=True,
    )

    if result.returncode == 0:
        typer.echo("Feast apply successful")
    else:
        typer.echo(f"Feast apply failed: {result.stderr}", err=True)
        raise typer.Exit(1)


# =============================================================================
# Training Commands
# =============================================================================

@app.command("train")
def train_model(
    isa: str = typer.Option(..., "--isa", help="ISA type"),
    version: str = typer.Option(..., "--version", "-v", help="Data version"),
    model_type: str = typer.Option("random_forest", "--model", "-m", help="Model type"),
    targets: str = typer.Option("clock_cycles", "--targets", "-t", help="Comma-separated targets"),
):
    """Train a model for an ISA."""
    from slidex.models.trainers import SklearnTrainer
    from slidex.models.trainers.base import TrainingConfig
    from slidex.data import DataSplitter
    from slidex.config import ISA as ISAEnum, ModelType as ModelTypeEnum

    isa_enum = ISAEnum(isa.lower())
    model_enum = ModelTypeEnum(model_type.lower())
    target_list = [TargetType(t.strip()) for t in targets.split(",")]

    settings = get_settings()
    splitter = DataSplitter(settings)

    # Load splits
    splits = splitter.load_all_splits(isa_enum, version)

    if not splits:
        typer.echo(f"No splits found for {isa} v{version}", err=True)
        raise typer.Exit(1)

    # Create trainer config
    config = TrainingConfig(
        isa=isa_enum,
        model_type=model_enum,
        targets=target_list,
        feature_columns=[],  # Auto-detect
    )

    trainer = SklearnTrainer(config)

    # Train
    from slidex.config import SplitType
    result = trainer.train_with_mlflow(
        train_df=splits[SplitType.TRAIN],
        test_df=splits[SplitType.TEST],
        val_df=splits.get(SplitType.VALIDATION),
        split_version=version,
    )

    typer.echo(f"Training complete:")
    typer.echo(f"  MLflow run: {result.mlflow_run_id}")
    typer.echo(f"  Model version: {result.mlflow_model_version}")
    typer.echo(f"  Test MAE: {result.metrics.get('test_mae', 'N/A')}")


# =============================================================================
# Model Management Commands
# =============================================================================

@app.command("promote")
def promote_model(
    isa: str = typer.Option(..., "--isa", help="ISA type"),
    stage: str = typer.Option("staging", "--stage", help="Target stage (staging or production)"),
    version: Optional[int] = typer.Option(None, "--version", "-v", help="Model version"),
):
    """Promote model to staging or production."""
    from slidex.models import ModelPromoter
    from slidex.config import ISA as ISAEnum

    isa_enum = ISAEnum(isa.lower())
    promoter = ModelPromoter()

    if stage.lower() == "staging":
        result = promoter.promote_to_staging(isa_enum, version=version)
    elif stage.lower() == "production":
        result = promoter.promote_to_production(isa_enum, version=version)
    else:
        typer.echo(f"Unknown stage: {stage}", err=True)
        raise typer.Exit(1)

    if result.promoted:
        typer.echo(f"Promoted {isa} v{result.model_version} to {result.to_stage}")
    else:
        typer.echo(f"Promotion failed: {result.reason}", err=True)


@app.command("list-models")
def list_models(
    isa: Optional[str] = typer.Option(None, "--isa", help="Filter by ISA"),
):
    """List registered models."""
    from slidex.models import ModelRegistry
    from slidex.config import ISA as ISAEnum

    registry = ModelRegistry()

    if isa:
        isa_enum = ISAEnum(isa.lower())
        versions = registry.list_versions(isa_enum)
        typer.echo(f"Model: {registry.get_model_name(isa_enum)}")
        for v in versions:
            typer.echo(f"  v{v['version']}: {v['stage']}")
    else:
        models = registry.list_models()
        for model in models:
            typer.echo(f"{model['name']}:")
            for v in model['latest_versions']:
                typer.echo(f"  v{v['version']}: {v['stage']}")


# =============================================================================
# Monitoring Commands
# =============================================================================

@app.command("detect-drift")
def detect_drift(
    isa: str = typer.Option(..., "--isa", help="ISA type"),
    reference_version: str = typer.Option(..., "--ref", help="Reference data version"),
    current_version: str = typer.Option(..., "--current", help="Current data version"),
    threshold: float = typer.Option(0.3, "--threshold", help="Drift threshold"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output JSON path"),
):
    """Detect data drift between versions."""
    from slidex.monitoring import DriftDetector
    from slidex.config import ISA as ISAEnum

    isa_enum = ISAEnum(isa.lower())
    detector = DriftDetector()

    result = detector.detect_drift_from_splits(
        isa=isa_enum,
        reference_version=reference_version,
        current_version=current_version,
        threshold=threshold,
    )

    typer.echo(f"Drift detection for {isa}:")
    typer.echo(f"  Drift share: {result.drift_share:.2%}")
    typer.echo(f"  Detected: {result.drift_detected}")
    typer.echo(f"  Should retrain: {result.should_retrain}")

    if output:
        detector.write_summary_json(result, output)


@app.command("check-quality")
def check_quality(
    isa: str = typer.Option(..., "--isa", help="ISA type"),
    version: str = typer.Option(..., "--version", "-v", help="Data version"),
):
    """Run data quality checks."""
    from slidex.monitoring import DataQualityChecker
    from slidex.data import MinioLoader
    from slidex.config import ISA as ISAEnum

    isa_enum = ISAEnum(isa.lower())
    settings = get_settings()
    minio = MinioLoader(settings)
    checker = DataQualityChecker(settings)

    # Load data
    path = f"{isa_enum.value}/{version}/train.parquet"
    df = minio.download_dataframe(settings.minio.bucket_cleaned, path, format="parquet")

    # Run checks
    report = checker.run_full_check(df, isa_enum, version)

    typer.echo(f"Quality report for {isa} v{version}:")
    typer.echo(f"  Rows: {report.total_rows}, Columns: {report.total_columns}")
    typer.echo(f"  Overall: {'PASSED' if report.overall_passed else 'FAILED'}")
    for check in report.checks:
        status = "PASS" if check.passed else "FAIL"
        typer.echo(f"    [{status}] {check.check_type}")


# =============================================================================
# Pipeline Commands
# =============================================================================

@app.command("run-pipeline")
def run_pipeline(
    isa: str = typer.Option(..., "--isa", help="ISA type"),
    source_dir: Path = typer.Option(..., "--source", "-s", help="Source data directory"),
    model_type: str = typer.Option("random_forest", "--model", "-m", help="Model type"),
):
    """Run full pipeline for an ISA."""
    from datetime import datetime

    version = datetime.now().strftime("%Y%m%d_%H%M%S")

    typer.echo(f"Running full pipeline for {isa} (version: {version})")

    # 1. Ingest
    typer.echo("1. Ingesting data...")
    ctx = typer.Context(app)
    ctx.invoke(ingest_data, source_dir=source_dir, version=version)

    # 2. Clean
    typer.echo("2. Cleaning data...")
    ctx.invoke(clean_data, isa=isa, version=version)

    # 3. Split
    typer.echo("3. Splitting data...")
    ctx.invoke(split_data, isa=isa, version=version)

    # 4. Engineer features
    typer.echo("4. Engineering features...")
    ctx.invoke(engineer_features, isa=isa, version=version)

    # 5. Train
    typer.echo("5. Training model...")
    ctx.invoke(train_model, isa=isa, version=version, model_type=model_type)

    # 6. Promote to staging
    typer.echo("6. Promoting to staging...")
    ctx.invoke(promote_model, isa=isa, stage="staging")

    typer.echo(f"Pipeline complete for {isa}!")


def main():
    """Entry point for CLI."""
    app()


if __name__ == "__main__":
    main()
