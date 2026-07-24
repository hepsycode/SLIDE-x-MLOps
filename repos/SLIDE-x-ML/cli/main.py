"""SLIDE-x-ML Command Line Interface."""

import logging
from pathlib import Path
from typing import Optional

import typer

from config.settings import (
    ISAType,
    ModelType,
    TargetType,
    get_settings,
    get_target_category,
    get_targets_for_isa,
    validate_target_for_isa,
)

app = typer.Typer(
    name="slidex-ml",
    help="SLIDE-x-ML MLOps Pipeline CLI",
    add_completion=False,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@app.command()
def ingest(
    source: Path = typer.Argument(..., help="Path to CSV files directory"),
    isa: Optional[str] = typer.Option(None, "--isa", "-i", help="ISA type (arm, atmega, leon3, riscv, thumb, artix7)"),
    version: Optional[str] = typer.Option(None, "--version", "-v", help="Dataset version"),
):
    """Ingest CSV files from SLIDE-x simulations."""
    from services.ingestion import DataLoader

    loader = DataLoader()

    isa_type = ISAType(isa) if isa else None

    typer.echo(f"Ingesting files from {source}...")
    results = loader.ingest_directory(source, isa=isa_type, version=version)

    success = [r for r in results if r.get("status") == "success"]
    failed = [r for r in results if r.get("status") != "success"]

    typer.echo(f"Ingested {len(success)} files successfully")
    if failed:
        typer.echo(f"{len(failed)} files failed", err=True)


@app.command()
def simulate(
    isa: str = typer.Argument(..., help="ISA type (arm, atmega, leon3, riscv, thumb, artix7)"),
    benchmark: str = typer.Option("CHStone", "--benchmark", "-b", help="Benchmark suite"),
):
    """Run SLIDE-x simulation using launch.sh.

    This executes the SLIDE-x simulation framework and saves sparse data to SLIDE-x-AGGR.
    """
    from services.aggregation import DataAggregator

    isa_type = ISAType(isa)
    aggregator = DataAggregator()

    typer.echo(f"Running SLIDE-x simulation for {isa} / {benchmark}...")
    typer.echo(f"This may take several hours. Please be patient.\n")

    success = aggregator.run_slidex_simulation(isa_type, benchmark)

    if success:
        typer.echo("\n✓ Simulation completed successfully")
        typer.echo(f"Sparse data saved to: /SLIDE-x-AGGR")
    else:
        typer.echo("\n❌ Simulation failed", err=True)
        raise typer.Exit(1)


@app.command()
def aggregate(
    isa: str = typer.Argument(..., help="ISA type"),
):
    """Aggregate sparse SLIDE-x data and upload to MinIO.

    This command executes the aggregation notebook pipeline and uploads
    the final train_test and ground_truth datasets to MinIO bucket 'raw'.

    Prerequisites:
    - Simulation must be completed (run manually by designers)
    - Data must be in /SLIDE-x/SLIDE-x-AGGR

    Notebook pipeline:
    1. SLIDE-x-AGGR-01_Pre-Input_CSV-RangeDefinition.ipynb
    2. SLIDE-x-AGGR-02_Pre-Input_CSV_CreateMatrixRange.ipynb
    3. SLIDE-x-AGGR-03_Pre_Input_CSV-ParserFile-Area-HW.ipynb
    4. SLIDE-x-AGGR-04_CreateTotalParameterMatrix.ipynb

    Output:
    - s3://raw/{isa}/{isa}_train_test.csv
    - s3://raw/{isa}/{isa}_ground_truth.csv
    """
    from services.aggregation.notebook_aggregator import NotebookAggregator

    isa_type = ISAType(isa)
    aggregator = NotebookAggregator()

    typer.echo(f"Starting aggregation pipeline for {isa}...\n")
    typer.echo("This will:")
    typer.echo("  1. Execute 4 aggregation notebooks")
    typer.echo("  2. Read TotalParameterMatrix.csv")
    typer.echo("  3. Split into train_test and ground_truth")
    typer.echo("  4. Upload to MinIO bucket 'raw'\n")

    success = aggregator.run_full_pipeline(isa_type)

    if success:
        typer.echo("\n✓ Aggregation pipeline completed successfully")
        typer.echo(f"Data available in MinIO bucket 'raw' under {isa}/")
    else:
        typer.echo("\n❌ Aggregation failed", err=True)
        typer.echo("Check logs for details")
        raise typer.Exit(1)


@app.command()
def prepare_data(
    isa: str = typer.Argument(..., help="ISA type"),
    benchmark: str = typer.Option("CHStone", "--benchmark", "-b", help="Benchmark suite"),
    skip_simulation: bool = typer.Option(False, "--skip-simulation", help="Skip simulation step"),
    skip_aggregation: bool = typer.Option(False, "--skip-aggregation", help="Skip aggregation step"),
):
    """Execute complete data preparation pipeline.

    Pipeline steps:
    1. Run SLIDE-x simulation (launch.sh) → SLIDE-x-AGGR
    2. Aggregate sparse data → cleaned data
    3. Split train/test and ground truth
    4. Save to raw storage → ready for ML pipeline

    Use --skip-simulation to use existing simulation data.
    Use --skip-aggregation to use existing aggregated data.
    """
    from services.aggregation import DataAggregator

    isa_type = ISAType(isa)
    aggregator = DataAggregator()

    typer.echo("\n" + "="*80)
    typer.echo("SLIDE-x Data Preparation Pipeline")
    typer.echo("="*80)
    typer.echo(f"ISA: {isa}")
    typer.echo(f"Benchmark: {benchmark}")
    if skip_simulation:
        typer.echo("⚠ Skipping simulation (using existing data)")
    if skip_aggregation:
        typer.echo("⚠ Skipping aggregation (using existing data)")
    typer.echo("="*80 + "\n")

    success = aggregator.run_full_pipeline(
        isa_type,
        benchmark=benchmark,
        skip_simulation=skip_simulation,
        skip_aggregation=skip_aggregation,
    )

    if success:
        typer.echo("\n✓ Data preparation completed!")
        typer.echo("\nNext steps:")
        typer.echo(f"  1. Verify data: ls /app/data/raw/{isa}/")
        typer.echo(f"  2. Start training: slidex-ml train {isa} --target <TARGET>")
    else:
        typer.echo("\n❌ Data preparation failed", err=True)
        raise typer.Exit(1)


@app.command()
def validate(
    isa: str = typer.Argument(..., help="ISA type"),
    version: str = typer.Option("latest", "--version", "-v", help="Dataset version"),
):
    """Run data quality validation."""
    from services.ingestion import DataLoader
    from services.validation import QualityChecker

    loader = DataLoader()
    checker = QualityChecker()

    isa_type = ISAType(isa)

    typer.echo(f"Loading data for {isa}...")
    datasets = loader.list_datasets(isa=isa_type)

    if not datasets:
        typer.echo(f"No datasets found for {isa}", err=True)
        raise typer.Exit(1)

    for ds in datasets:
        df = loader.load_parquet(ds["object_path"])
        report = checker.run_all_checks(df, isa=isa_type, version=version)

        status = "PASS" if report.passed else "FAIL"
        typer.echo(f"[{status}] {ds['object_path']}: score={report.score}")

        if not report.passed:
            for err in report.errors:
                typer.echo(f"  Error: {err}", err=True)


@app.command()
def clean(
    isa: str = typer.Argument(..., help="ISA type"),
    version: str = typer.Option("latest", "--version", "-v", help="Dataset version"),
    outlier_threshold: float = typer.Option(3.0, "--threshold", "-t", help="Outlier z-score threshold"),
):
    """Clean and preprocess data."""
    from services.ingestion import DataLoader
    from services.validation import DataCleaner

    loader = DataLoader()
    cleaner = DataCleaner()

    isa_type = ISAType(isa)

    typer.echo(f"Cleaning data for {isa}...")
    datasets = loader.list_datasets(isa=isa_type)

    for ds in datasets:
        if "raw/" not in ds["object_path"]:
            continue

        df = loader.load_parquet(ds["object_path"])
        df_cleaned = cleaner.clean(df, isa=isa_type, outlier_threshold=outlier_threshold)

        cleaned_path = ds["object_path"].replace("raw/", "cleaned/")
        loader._upload_parquet(df_cleaned, cleaned_path)

        typer.echo(f"Cleaned {ds['object_path']} -> {cleaned_path}")
        typer.echo(f"  Rows: {len(df)} -> {len(df_cleaned)}")


@app.command()
def engineer(
    isa: str = typer.Argument(..., help="ISA type"),
    version: str = typer.Option("latest", "--version", "-v", help="Dataset version"),
):
    """Compute derived features."""
    from services.ingestion import DataLoader
    from services.feature_engineering import FeatureEngineer

    loader = DataLoader()
    feat_engineer = FeatureEngineer()

    isa_type = ISAType(isa)

    typer.echo(f"Engineering features for {isa}...")
    datasets = loader.list_datasets(isa=isa_type, stage="cleaned")

    for ds in datasets:

        df = loader.load_parquet(ds["object_path"])
        df_features = feat_engineer.compute_all_features(df, isa=isa_type)

        feature_path = ds["object_path"].replace("cleaned/", "features/")
        loader._upload_parquet(df_features, feature_path)

        typer.echo(f"Features computed: {len(df_features.columns)} columns")


@app.command()
def split(
    isa: str = typer.Argument(..., help="ISA type"),
    version: str = typer.Option("latest", "--version", "-v", help="Dataset version"),
    test_size: float = typer.Option(0.15, "--test-size", help="Test set proportion"),
    val_size: float = typer.Option(0.15, "--val-size", help="Validation set proportion"),
):
    """Split data into train/val/test sets."""
    from services.ingestion import DataLoader
    from services.feature_engineering import DataSplitter

    loader = DataLoader()
    splitter = DataSplitter()

    isa_type = ISAType(isa)

    typer.echo(f"Splitting data for {isa}...")
    datasets = loader.list_datasets(isa=isa_type, stage="features")

    for ds in datasets:

        df = loader.load_parquet(ds["object_path"])
        result = splitter.split_and_save(df, isa=isa_type, version=version)

        base_path = ds["object_path"].replace("features/", "splits/")
        for split_name, split_df in result["splits"].items():
            split_path = base_path.replace(".parquet", f"_{split_name}.parquet")
            loader._upload_parquet(split_df, split_path)
            typer.echo(f"  {split_name}: {len(split_df)} rows")


@app.command()
def prepare_training(
    isa: str = typer.Argument(..., help="ISA type"),
    test_size: float = typer.Option(0.20, "--test-size", help="Test set proportion"),
    val_size: float = typer.Option(0.20, "--val-size", help="Validation set proportion"),
):
    """Prepare training data from aggregated CSV files in MinIO.

    This command:
    1. Loads ALL {isa}_train_test.csv files from bucket 'raw' for the specified ISA
    2. Concatenates them into a single dataset (supports multiple simulation runs)
    3. Splits into train/val/test sets
    4. Saves as parquet files in 'splits/' stage for training

    Example:
        slidex-ml prepare-training leon3
        slidex-ml prepare-training arm --test-size 0.15 --val-size 0.15
    """
    from services.ingestion import DataLoader
    from sklearn.model_selection import train_test_split

    loader = DataLoader()
    isa_type = ISAType(isa)

    typer.echo(f"Preparing training data for {isa}...")
    typer.echo("=" * 60)

    # Load all aggregated train_test CSV files
    try:
        df_combined = loader.load_aggregated_train_test(isa_type)
    except FileNotFoundError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1)

    typer.echo(f"Total dataset size: {len(df_combined)} rows, {len(df_combined.columns)} columns")

    # Split into train/val/test
    train_ratio = 1.0 - test_size - val_size

    # First split: train+val vs test
    df_trainval, df_test = train_test_split(
        df_combined,
        test_size=test_size,
        random_state=42,
        shuffle=True,
    )

    # Second split: train vs val
    val_ratio_adjusted = val_size / (train_ratio + val_size)
    df_train, df_val = train_test_split(
        df_trainval,
        test_size=val_ratio_adjusted,
        random_state=42,
        shuffle=True,
    )

    typer.echo("\nDataset splits:")
    typer.echo(f"  Train: {len(df_train)} rows ({len(df_train)/len(df_combined)*100:.1f}%)")
    typer.echo(f"  Val:   {len(df_val)} rows ({len(df_val)/len(df_combined)*100:.1f}%)")
    typer.echo(f"  Test:  {len(df_test)} rows ({len(df_test)/len(df_combined)*100:.1f}%)")

    # Save to MinIO as parquet in splits/ stage
    version = loader.generate_version(prefix="aggregated_")

    splits = {
        "train": df_train,
        "val": df_val,
        "test": df_test,
    }

    typer.echo(f"\nSaving splits to MinIO (version: {version})...")
    for split_name, split_df in splits.items():
        split_path = f"splits/{isa_type.value}/{version}/data_{split_name}.parquet"
        loader._upload_parquet(split_df, split_path)
        typer.echo(f"  ✓ {split_path}")

    typer.echo("\n" + "=" * 60)
    typer.echo("✓ Training data prepared successfully!")
    typer.echo(f"  Version: {version}")
    typer.echo(f"  Location: splits/{isa_type.value}/{version}/")
    typer.echo("\nYou can now train models with:")
    typer.echo(f"  slidex-ml train {isa} --target <target> --version {version}")


@app.command()
def train(
    isa: str = typer.Argument(..., help="ISA type"),
    target: str = typer.Option(..., "--target", "-t", help="Target column to predict (single target)"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Specific model type (default: use config)"),
    version: str = typer.Option("latest", "--version", "-v", help="Dataset version"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to models config YAML file"),
    profile: str = typer.Option("quick", "--profile", "-p", help="Config profile to use (quick, boosting, ensemble, linear, all)"),
):
    """Train models for a single ISA/target combination.

    Each model predicts exactly ONE target. Use train-all to train
    models for all valid targets of an ISA.

    Use --config and --profile to specify which models to train with custom parameters.
    If --model is specified, only that model will be trained (ignores --config and --profile).
    """
    from services.ingestion import DataLoader
    from services.training import AutoMLTrainer
    from services.validation import DataCleaner

    loader = DataLoader()
    trainer = AutoMLTrainer()
    cleaner = DataCleaner()

    isa_type = ISAType(isa)
    target_type = TargetType(target)

    # Validate target for ISA
    if not validate_target_for_isa(isa_type, target_type):
        valid = [t.value for t in get_targets_for_isa(isa_type)]
        typer.echo(
            f"Error: Target '{target}' is not valid for ISA '{isa}'. "
            f"Valid targets: {valid}",
            err=True,
        )
        raise typer.Exit(1)

    typer.echo(f"Training models for {isa}/{target}...")

    # Load splits
    datasets = loader.list_datasets(isa=isa_type, stage="splits")
    train_ds = next((d for d in datasets if "_train.parquet" in d["object_path"]), None)
    val_ds = next((d for d in datasets if "_val.parquet" in d["object_path"]), None)

    if not train_ds:
        typer.echo("No training data found", err=True)
        raise typer.Exit(1)

    df_train = loader.load_parquet(train_ds["object_path"])
    df_val = loader.load_parquet(val_ds["object_path"]) if val_ds else None

    # Split features from target (excludes ALL target columns from features)
    X_train, y_train = cleaner.split_features_target(df_train, target_type, isa_type)

    X_val, y_val = None, None
    if df_val is not None:
        X_val, y_val = cleaner.split_features_target(df_val, target_type, isa_type)

    # Determine training method
    if model:
        # Train single specific model
        typer.echo(f"Training single model: {model}")
        model_types = [ModelType(model)]
        results = trainer.train_all_models(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            isa=isa_type,
            target=target_type,
            model_types=model_types,
        )
    else:
        # Train from config file
        typer.echo(f"Training from config profile: {profile}")
        results = trainer.train_from_config(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            isa=isa_type,
            target=target_type,
            config_path=config,
            profile=profile,
        )

    typer.echo(f"\nTraining Results for {isa}/{target}:")
    typer.echo("-" * 60)
    for r in results:
        typer.echo(f"{r.model_type:25} MAE={r.metrics['mae']:.4f}  R2={r.metrics['r2']:.4f}")

    if results:
        best = trainer.select_best_model(results)
        typer.echo(f"\nBest model: {best.model_type}")
        typer.echo(f"  Registered as: slidex-{isa}-{target}")


@app.command()
def train_all(
    isa: str = typer.Argument(..., help="ISA type"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Specific model type (default: all)"),
    version: str = typer.Option("latest", "--version", "-v", help="Dataset version"),
):
    """Train models for ALL valid targets of an ISA.

    SW ISAs (arm, atmega, leon3, riscv, thumb): trains 5 models
      (text, data, bss, clockCycles, assemblyInstr)
    HW ISA (artix7): trains 9 models
      (DSP, BRAM, Flip_Flop, Area, min_Slack, Max_Freq, Clock_Cycles, Time, Energy)
    """
    isa_type = ISAType(isa)
    targets = get_targets_for_isa(isa_type)

    typer.echo("=" * 60)
    typer.echo(f"Training ALL targets for {isa} ({len(targets)} targets)")
    typer.echo("=" * 60)

    for i, target_type in enumerate(targets, 1):
        typer.echo(f"\n[{i}/{len(targets)}] Target: {target_type.value}")
        typer.echo("-" * 40)
        train(isa=isa, target=target_type.value, model=model, version=version)

    typer.echo("\n" + "=" * 60)
    typer.echo(f"All {len(targets)} targets trained for {isa}")
    typer.echo("=" * 60)


@app.command()
def evaluate(
    isa: str = typer.Argument(..., help="ISA type"),
    target: str = typer.Option(..., "--target", "-t", help="Target column"),
    version: Optional[str] = typer.Option(None, "--version", "-v", help="Model version"),
):
    """Evaluate production model for a single target."""
    from services.ingestion import DataLoader
    from services.evaluation import ModelEvaluator
    from services.validation import DataCleaner

    loader = DataLoader()
    evaluator = ModelEvaluator()
    cleaner = DataCleaner()

    isa_type = ISAType(isa)
    target_type = TargetType(target)

    # Validate target for ISA
    if not validate_target_for_isa(isa_type, target_type):
        valid = [t.value for t in get_targets_for_isa(isa_type)]
        typer.echo(
            f"Error: Target '{target}' is not valid for ISA '{isa}'. "
            f"Valid targets: {valid}",
            err=True,
        )
        raise typer.Exit(1)

    typer.echo(f"Evaluating model for {isa}/{target}...")

    # Load test data
    datasets = loader.list_datasets(isa=isa_type, stage="splits")
    test_ds = next((d for d in datasets if "_test.parquet" in d["object_path"]), None)

    if not test_ds:
        typer.echo("No test data found", err=True)
        raise typer.Exit(1)

    df_test = loader.load_parquet(test_ds["object_path"])
    X_test, y_test = cleaner.split_features_target(df_test, target_type, isa_type)

    result = evaluator.evaluate_from_registry(
        isa=isa_type,
        target=target_type,
        X_test=X_test,
        y_test=y_test,
        version=version,
    )

    typer.echo(f"\nEvaluation Results for {isa}/{target}:")
    typer.echo("-" * 40)
    for metric, value in result.metrics.items():
        typer.echo(f"{metric:20} {value:.4f}")


@app.command()
def evaluate_all(
    isa: str = typer.Argument(..., help="ISA type"),
    version: Optional[str] = typer.Option(None, "--version", "-v", help="Model version"),
):
    """Evaluate production models for ALL valid targets of an ISA."""
    isa_type = ISAType(isa)
    targets = get_targets_for_isa(isa_type)

    typer.echo("=" * 60)
    typer.echo(f"Evaluating ALL targets for {isa} ({len(targets)} targets)")
    typer.echo("=" * 60)

    for i, target_type in enumerate(targets, 1):
        typer.echo(f"\n[{i}/{len(targets)}] Target: {target_type.value}")
        try:
            evaluate(isa=isa, target=target_type.value, version=version)
        except (typer.Exit, Exception) as e:
            typer.echo(f"  Evaluation failed: {e}", err=True)

    typer.echo("\n" + "=" * 60)
    typer.echo(f"Evaluation complete for {isa}")
    typer.echo("=" * 60)


@app.command()
def promote(
    isa: str = typer.Argument(..., help="ISA type"),
    target: str = typer.Option(..., "--target", "-t", help="Target column"),
    version: str = typer.Argument(..., help="Model version to promote"),
    stage: str = typer.Option("Staging", "--stage", "-s", help="Target stage (Staging, Production)"),
):
    """Promote model to a new stage."""
    from services.training import ModelRegistry

    registry = ModelRegistry()

    isa_type = ISAType(isa)
    target_type = TargetType(target)

    typer.echo(f"Promoting model slidex-{isa}-{target} v{version} to {stage}...")

    registry.promote_model(
        isa=isa_type,
        target=target_type,
        version=version,
        stage=stage,
    )

    typer.echo(f"Model promoted to {stage}")


@app.command()
def predict(
    isa: str = typer.Argument(..., help="ISA type"),
    target: str = typer.Option(..., "--target", "-t", help="Target column"),
    input_file: Path = typer.Argument(..., help="Path to input CSV file"),
):
    """Generate predictions for new data (single target)."""
    import pandas as pd
    from services.inference import ModelPredictor

    predictor = ModelPredictor()

    isa_type = ISAType(isa)
    target_type = TargetType(target)

    typer.echo(f"Loading data from {input_file}...")
    df = pd.read_csv(input_file)

    result = predictor.predict(
        isa=isa_type,
        target=target_type,
        features=df,
    )

    typer.echo(f"\nPredictions for {isa}/{target} ({len(result['predictions'])} samples):")
    for i, pred in enumerate(result["predictions"][:10]):
        typer.echo(f"  Sample {i+1}: {pred:.4f}")

    if len(result["predictions"]) > 10:
        typer.echo(f"  ... and {len(result['predictions']) - 10} more")


@app.command()
def list_models():
    """List all registered models."""
    from services.training import ModelRegistry

    registry = ModelRegistry()

    models = registry.list_all_models()

    if not models:
        typer.echo("No models registered")
        return

    typer.echo("\nRegistered Models:")
    typer.echo("-" * 60)
    for model in models:
        typer.echo(f"\n{model['name']}:")
        for v in model["latest_versions"]:
            typer.echo(f"  v{v['version']} - {v['stage']} ({v['status']})")


@app.command()
def list_targets(
    isa: str = typer.Argument(..., help="ISA type"),
):
    """List valid prediction targets for an ISA."""
    isa_type = ISAType(isa)
    targets = get_targets_for_isa(isa_type)
    category = get_target_category(isa_type)

    typer.echo(f"\nValid targets for {isa} ({category.value.upper()}):")
    typer.echo("-" * 40)
    for t in targets:
        typer.echo(f"  {t.value}")
    typer.echo(f"\nTotal: {len(targets)} targets")


@app.command()
def list_datasets(
    isa: Optional[str] = typer.Option(None, "--isa", "-i", help="Filter by ISA"),
):
    """List available datasets."""
    from services.ingestion import DataLoader

    loader = DataLoader()

    isa_type = ISAType(isa) if isa else None
    datasets = loader.list_datasets(isa=isa_type)

    if not datasets:
        typer.echo("No datasets found")
        return

    typer.echo("\nAvailable Datasets:")
    typer.echo("-" * 80)
    for ds in datasets:
        typer.echo(f"{ds['isa']:10} {ds['version']:20} {ds['file_type']:15} {ds['object_path']}")


@app.command()
def run_pipeline(
    isa: str = typer.Argument(..., help="ISA type"),
    source: Path = typer.Argument(..., help="Path to source CSV files"),
    target: Optional[str] = typer.Option(None, "--target", "-t", help="Single target (default: all targets for ISA)"),
):
    """Run the complete MLOps pipeline.

    If --target is specified, trains only that target.
    Otherwise, trains ALL valid targets for the ISA.
    """
    isa_type = ISAType(isa)

    if target:
        targets = [TargetType(target)]
    else:
        targets = get_targets_for_isa(isa_type)

    typer.echo("=" * 60)
    typer.echo("SLIDE-x-ML Full Pipeline")
    typer.echo(f"ISA: {isa} | Targets: {len(targets)}")
    typer.echo("=" * 60)

    # Step 1: Ingest
    typer.echo("\n[1/6] Ingesting data...")
    ingest(source=source, isa=isa, version=None)

    # Step 2: Validate
    typer.echo("\n[2/6] Validating data...")
    validate(isa=isa, version="latest")

    # Step 3: Clean
    typer.echo("\n[3/6] Cleaning data...")
    clean(isa=isa, version="latest", outlier_threshold=3.0)

    # Step 4: Engineer features
    typer.echo("\n[4/6] Engineering features...")
    engineer(isa=isa, version="latest")

    # Step 5: Split
    typer.echo("\n[5/6] Splitting data...")
    split(isa=isa, version="latest", test_size=0.15, val_size=0.15)

    # Step 6: Train all targets
    typer.echo(f"\n[6/6] Training models ({len(targets)} targets)...")
    for i, target_type in enumerate(targets, 1):
        typer.echo(f"\n  [{i}/{len(targets)}] Training target: {target_type.value}")
        train(isa=isa, target=target_type.value, model=None, version="latest")

    typer.echo("\n" + "=" * 60)
    typer.echo("Pipeline complete!")
    typer.echo(f"Trained {len(targets)} single-target models for {isa}:")
    for t in targets:
        typer.echo(f"  slidex-{isa}-{t.value}")
    typer.echo("=" * 60)


@app.command()
def full_pipeline(
    isa: str = typer.Argument(..., help="ISA type (arm, atmega, leon3, riscv, thumb, artix7)"),
    profile: str = typer.Option("quick", "--profile", "-p", help="Training profile (quick, boosting, ensemble, linear, all)"),
    target: Optional[str] = typer.Option(None, "--target", "-t", help="Single target (default: all targets for ISA)"),
    dataset_dir: Optional[Path] = typer.Option(None, "--dataset-dir", "-d", help="Path to CSV dataset directory"),
    reports_dir: Optional[Path] = typer.Option(None, "--reports-dir", "-r", help="Path to save reports"),
    test_size: float = typer.Option(0.20, "--test-size", help="Test set proportion"),
    val_size: float = typer.Option(0.20, "--val-size", help="Validation set proportion"),
):
    """Run the complete ML pipeline from pre-existing CSV files.

    This command:
    1. Reads 4 CSV files for the ISA from the dataset directory
    2. Merges them and splits by FUNCTION (ground truth vs train/test)
    3. Uploads to MinIO with timestamped folders
    4. Splits into train/val/test parquet files
    5. Trains models for all targets (or single target)
    6. Evaluates on ground truth data
    7. Generates CSV reports (training results, GT predictions, timing)

    Example:
        slidex-ml full-pipeline leon3
        slidex-ml full-pipeline arm --profile boosting --target clockCycles
        slidex-ml full-pipeline artix7 --profile all
    """
    from services.pipeline import PipelineOrchestrator

    isa_type = ISAType(isa)

    target_type = None
    if target:
        target_type = TargetType(target)
        if not validate_target_for_isa(isa_type, target_type):
            valid = [t.value for t in get_targets_for_isa(isa_type)]
            typer.echo(
                f"Error: Target '{target}' is not valid for ISA '{isa}'. "
                f"Valid targets: {valid}",
                err=True,
            )
            raise typer.Exit(1)

    orchestrator = PipelineOrchestrator()
    success = orchestrator.run(
        isa=isa_type,
        profile=profile,
        target=target_type,
        dataset_dir=dataset_dir,
        reports_dir=reports_dir,
        test_size=test_size,
        val_size=val_size,
    )

    if not success:
        raise typer.Exit(1)


@app.command()
def batch_inference(
    config_file: Path = typer.Argument(..., help="Path to inference config JSON file"),
    slidex_root: Path = typer.Option("/root/SLIDE-x", help="Path to SLIDE-x installation"),
    output_dir: Path = typer.Option("./inference_results", help="Output directory for results"),
    model_version: Optional[str] = typer.Option(None, help="Specific model version (default: Production)"),
):
    """Run batch inference with SLIDE-x feature extraction (fast path).

    This command:
    1. Extracts features using SLIDE-x (without simulation)
    2. Loads trained models from MLflow
    3. Generates predictions for all specified targets
    4. Saves results to CSV

    Config file format (JSON):
    {
        "benchmarkFolder": "/path/to/benchmarks",
        "optFlagsArr": ["-O2"],
        "optNameFolderArr": ["O2"],
        "filess": ["file1.c", "file2.c"],
        "targets": ["clockCycles", "text", "data"],
        "functions": ["func1", "func2"],
        "isa": "arm",
        "SimExe": 0
    }
    """
    from services.inference.batch_inference import BatchInferenceService, SLIDEXInferenceConfig
    import json

    # Load config
    with open(config_file, "r") as f:
        config_data = json.load(f)

    config = SLIDEXInferenceConfig.from_dict(config_data)

    typer.echo(f"Running batch inference for ISA: {config.isa}")
    typer.echo(f"Targets: {config.targets}")
    typer.echo(f"Functions: {len(config.functions)}")
    typer.echo(f"Simulation: {'DISABLED' if config.sim_exe == 0 else 'ENABLED'}")

    # Run inference
    service = BatchInferenceService()
    result = service.run_batch_inference(
        config=config,
        slidex_root=slidex_root,
        output_dir=output_dir,
        model_version=model_version,
    )

    if result["status"] == "success":
        typer.echo(f"\n✓ Inference completed successfully!")
        typer.echo(f"Results saved to: {result['results_file']}")
        typer.echo(f"Processed {result['num_samples']} samples across {result['num_targets']} targets")
    else:
        typer.echo(f"\n✗ Inference failed: {result.get('error', 'Unknown error')}", err=True)
        raise typer.Exit(1)


@app.command()
def inference_from_csv(
    features_csv: Path = typer.Argument(..., help="Path to extracted features CSV"),
    isa: str = typer.Argument(..., help="ISA type"),
    targets: str = typer.Option(..., "--targets", "-t", help="Comma-separated target names"),
    output_dir: Path = typer.Option("./inference_results", help="Output directory for results"),
    model_version: Optional[str] = typer.Option(None, help="Specific model version"),
):
    """Run inference from pre-extracted features CSV (no SLIDE-x execution)."""
    from services.inference.batch_inference import BatchInferenceService

    target_list = [t.strip() for t in targets.split(",")]

    typer.echo(f"Running inference from CSV: {features_csv}")
    typer.echo(f"ISA: {isa}")
    typer.echo(f"Targets: {target_list}")

    service = BatchInferenceService()
    result = service.run_inference_from_features(
        features_csv=features_csv,
        isa=isa,
        targets=target_list,
        output_dir=output_dir,
        model_version=model_version,
    )

    if result["status"] == "success":
        typer.echo(f"\n✓ Inference completed!")
        typer.echo(f"Results: {result['results_file']}")
    else:
        typer.echo(f"\n✗ Failed: {result.get('error')}", err=True)
        raise typer.Exit(1)


@app.command()
def train_incremental(
    isa: str = typer.Argument(..., help="ISA type"),
    target: str = typer.Argument(..., help="Target metric"),
    new_dataset: str = typer.Argument(..., help="Path to new dataset in MinIO"),
    max_historical: int = typer.Option(5, help="Max number of historical datasets to merge"),
    profile: str = typer.Option("all", help="Training profile"),
):
    """Train models incrementally with historical + new data.

    This command:
    1. Merges historical datasets with new data
    2. Trains models using combined dataset
    3. Registers best model to MLflow
    """
    from services.training.incremental import IncrementalTrainer

    isa_type = ISAType(isa)
    target_type = TargetType(target)

    typer.echo(f"Starting incremental training for {isa}/{target}")
    typer.echo(f"New dataset: {new_dataset}")
    typer.echo(f"Max historical datasets: {max_historical}")
    typer.echo(f"Profile: {profile}")

    trainer = IncrementalTrainer()
    results = trainer.train_incremental(
        isa=isa_type,
        target=target_type,
        new_dataset_path=new_dataset,
        max_historical=max_historical,
        profile=profile,
    )

    if results:
        best = min(results, key=lambda r: r.metrics["mae"])
        typer.echo(f"\n✓ Incremental training completed!")
        typer.echo(f"Best model: {best.model_type}")
        typer.echo(f"  MAE: {best.metrics['mae']:.4f}")
        typer.echo(f"  R²: {best.metrics['r2']:.4f}")
        typer.echo(f"  NRMSE: {best.metrics['nrmse']:.4f}")
    else:
        typer.echo("\n✗ No models trained successfully", err=True)
        raise typer.Exit(1)


@app.command()
def check_degradation(
    isa: str = typer.Argument(..., help="ISA type"),
    target: str = typer.Argument(..., help="Target metric"),
    new_dataset: str = typer.Argument(..., help="Path to new dataset for evaluation"),
    threshold: float = typer.Option(0.10, help="Degradation threshold (e.g., 0.10 = 10%)"),
):
    """Check if model needs retraining due to performance degradation."""
    from services.training.incremental import IncrementalTrainer

    isa_type = ISAType(isa)
    target_type = TargetType(target)

    trainer = IncrementalTrainer()
    should_retrain, metrics = trainer.should_retrain(
        isa=isa_type,
        target=target_type,
        new_dataset_path=new_dataset,
        performance_threshold=threshold,
    )

    typer.echo(f"\nModel Degradation Check: {isa}/{target}")
    typer.echo("=" * 60)
    typer.echo(f"Current MAE: {metrics.get('current_mae', 'N/A'):.4f}")
    typer.echo(f"Baseline MAE: {metrics.get('baseline_mae', 'N/A'):.4f}")
    typer.echo(f"MAE Degradation: {metrics.get('mae_degradation_pct', 0):.2f}%")
    typer.echo(f"Current R²: {metrics.get('current_r2', 'N/A'):.4f}")
    typer.echo(f"Baseline R²: {metrics.get('baseline_r2', 'N/A'):.4f}")
    typer.echo(f"R² Degradation: {metrics.get('r2_degradation_pct', 0):.2f}%")
    typer.echo("=" * 60)

    if should_retrain:
        typer.echo(f"⚠️  Retraining RECOMMENDED (threshold: {threshold*100:.0f}%)")
        raise typer.Exit(1)
    else:
        typer.echo(f"✓ Model performance is acceptable")
        raise typer.Exit(0)


@app.command()
def list_bentoml_models(
    isa: Optional[str] = typer.Option(None, help="Filter by ISA"),
    target: Optional[str] = typer.Option(None, help="Filter by target"),
):
    """List all models in BentoML store."""
    from services.serving import BentoMLModelManager

    isa_type = ISAType(isa) if isa else None
    target_type = TargetType(target) if target else None

    manager = BentoMLModelManager()
    models = manager.list_models(isa=isa_type, target=target_type)

    if not models:
        typer.echo("No models found in BentoML store")
        return

    typer.echo(f"\nBentoML Models ({len(models)} total):")
    typer.echo("=" * 80)

    for model in models:
        typer.echo(f"\n📦 {model['tag']}")
        typer.echo(f"   ISA: {model['isa']}")
        typer.echo(f"   Target: {model['target']}")
        typer.echo(f"   Created: {model['creation_time']}")

        if model.get('metadata'):
            metrics = model['metadata']
            if 'mae' in metrics:
                typer.echo(f"   MAE: {metrics['mae']:.4f}")
            if 'r2' in metrics:
                typer.echo(f"   R²: {metrics['r2']:.4f}")


@app.command()
def export_bentoml_model(
    isa: str = typer.Argument(..., help="ISA type"),
    target: str = typer.Argument(..., help="Target metric"),
    output_dir: Path = typer.Argument(..., help="Output directory"),
    version: Optional[str] = typer.Option(None, help="Model version (default: latest)"),
    format: str = typer.Option("bentoml", help="Export format: bentoml, sklearn, onnx"),
):
    """Export BentoML model for distribution.

    Formats:
    - bentoml: BentoML model format (portable across systems)
    - sklearn: Raw sklearn pickle file
    - onnx: ONNX format (requires skl2onnx)
    """
    from services.serving import BentoMLModelManager

    isa_type = ISAType(isa)
    target_type = TargetType(target)

    manager = BentoMLModelManager()

    typer.echo(f"Exporting model {isa}/{target} (format: {format})...")

    try:
        export_path = manager.export_model(
            isa=isa_type,
            target=target_type,
            output_dir=output_dir,
            version=version,
            format=format,
        )

        typer.echo(f"\n✓ Model exported successfully!")
        typer.echo(f"Path: {export_path}")
        typer.echo(f"Size: {export_path.stat().st_size / (1024*1024):.2f} MB")

    except Exception as e:
        typer.echo(f"\n✗ Export failed: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def build_bento(
    isa: str = typer.Argument(..., help="ISA type"),
    target: str = typer.Argument(..., help="Target metric"),
    output_dir: Path = typer.Option("./bentos", help="Output directory for Bento"),
    version: Optional[str] = typer.Option(None, help="Model version (default: latest)"),
):
    """Build BentoML service for deployment.

    Creates a deployable Bento that includes:
    - Trained model
    - Service API endpoints
    - Dependencies
    - Configuration
    """
    from services.serving import build_bento as build_bento_func

    isa_type = ISAType(isa)
    target_type = TargetType(target)

    typer.echo(f"Building Bento for {isa}/{target}...")

    try:
        bento_path = build_bento_func(
            isa=isa_type,
            target=target_type,
            version=version,
            output_dir=output_dir,
        )

        typer.echo(f"\n✓ Bento built successfully!")
        typer.echo(f"Location: {bento_path}")
        typer.echo(f"\nTo serve locally:")
        typer.echo(f"  bentoml serve slidex_{isa}_{target}_service:latest")
        typer.echo(f"\nTo containerize:")
        typer.echo(f"  bentoml containerize slidex_{isa}_{target}_service:latest")

    except Exception as e:
        typer.echo(f"\n✗ Build failed: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def delete_bentoml_model(
    isa: str = typer.Argument(..., help="ISA type"),
    target: str = typer.Argument(..., help="Target metric"),
    version: Optional[str] = typer.Option(None, help="Model version (if None, deletes all)"),
    confirm: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
):
    """Delete model from BentoML store."""
    from services.serving import BentoMLModelManager

    isa_type = ISAType(isa)
    target_type = TargetType(target)

    model_name = f"slidex-{isa}-{target}"

    if not confirm:
        if version:
            msg = f"Delete {model_name}:{version}?"
        else:
            msg = f"Delete ALL versions of {model_name}?"

        if not typer.confirm(msg):
            typer.echo("Cancelled")
            raise typer.Exit(0)

    manager = BentoMLModelManager()

    if manager.delete_model(isa=isa_type, target=target_type, version=version):
        typer.echo(f"✓ Model deleted successfully")
    else:
        typer.echo(f"✗ Failed to delete model", err=True)
        raise typer.Exit(1)


@app.command()
def get_best_bentoml_model(
    isa: str = typer.Argument(..., help="ISA type"),
    target: str = typer.Argument(..., help="Target metric"),
    metric: str = typer.Option("mae", help="Metric to use for selection (mae, r2, nrmse, etc.)"),
):
    """Find best BentoML model based on performance metric."""
    from services.serving import BentoMLModelManager

    isa_type = ISAType(isa)
    target_type = TargetType(target)

    manager = BentoMLModelManager()
    best = manager.get_best_model(isa=isa_type, target=target_type, metric=metric)

    if not best:
        typer.echo(f"No models found for {isa}/{target}", err=True)
        raise typer.Exit(1)

    typer.echo(f"\n🏆 Best Model for {isa}/{target} (by {metric}):")
    typer.echo("=" * 80)
    typer.echo(f"Tag: {best['tag']}")
    typer.echo(f"Version: {best['version']}")
    typer.echo(f"Created: {best['creation_time']}")

    metadata = best.get("metadata", {})
    typer.echo(f"\nModel Info:")
    typer.echo(f"  Type: {metadata.get('model_type', 'N/A')}")
    typer.echo(f"  Features: {metadata.get('num_features', 'N/A')}")

    typer.echo(f"\nPerformance Metrics:")
    for metric_name in ["mae", "rmse", "r2", "nrmse", "nrmspe", "mape"]:
        value = metadata.get(metric_name)
        if value is not None:
            if metric_name == "nrmspe":
                typer.echo(f"  {metric_name.upper()}: {value:.2f}%")
            else:
                typer.echo(f"  {metric_name.upper()}: {value:.4f}")

    if metadata.get('top_features'):
        typer.echo(f"\nTop 10 Important Features:")
        for feat, importance in metadata['top_features'][:10]:
            typer.echo(f"  {feat:30} {importance:.4f}")


@app.command()
def compare_bentoml_models(
    isa: str = typer.Argument(..., help="ISA type"),
    target: str = typer.Argument(..., help="Target metric"),
):
    """Compare all BentoML models for ISA/target."""
    from services.serving import BentoMLModelManager

    isa_type = ISAType(isa)
    target_type = TargetType(target)

    manager = BentoMLModelManager()
    df = manager.compare_models(isa=isa_type, target=target_type)

    if df.empty:
        typer.echo(f"No models found for {isa}/{target}", err=True)
        raise typer.Exit(1)

    typer.echo(f"\nModel Comparison for {isa}/{target}:")
    typer.echo("=" * 80)
    typer.echo(df.to_string(index=False))
    typer.echo("=" * 80)
    typer.echo(f"\nTotal models: {len(df)}")
    typer.echo(f"Best by MAE: {df.iloc[0]['tag']}")


@app.command()
def serve(
    isa: str = typer.Argument(..., help="ISA type"),
    target: str = typer.Argument(..., help="Target metric"),
    port: int = typer.Option(3000, help="Server port"),
    host: str = typer.Option("0.0.0.0", help="Server host"),
    version: Optional[str] = typer.Option(None, help="Model version (default: latest)"),
):
    """Serve BentoML model via HTTP API.

    Starts a REST API server with the following endpoints:
    - POST /predict - Single prediction
    - POST /predict_batch - Batch predictions
    - GET /info - Model information
    - GET /health - Health check

    Example:
        slidex-ml serve arm clockCycles --port 3000

        # Test with curl:
        curl -X POST http://localhost:3000/predict \\
          -d '{"features": [1.5, 2.3, 4.1, ...]}'
    """
    import subprocess
    import sys

    script_path = Path(__file__).parent.parent / "scripts" / "serve_model.py"

    cmd = [
        sys.executable,
        str(script_path),
        isa,
        target,
        "--port", str(port),
        "--host", host,
    ]

    if version:
        cmd.extend(["--version", version])

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        typer.echo("\n\n✓ Server stopped")
    except Exception as e:
        typer.echo(f"\n✗ Server failed: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def evaluate_groundtruth(
    isa: str = typer.Argument(..., help="ISA type"),
    target: str = typer.Argument(..., help="Target metric"),
    model_version: Optional[str] = typer.Option(None, help="Specific model version (default: latest)"),
):
    """Evaluate model on ground truth data from MinIO.

    This command:
    1. Loads ground truth CSV from MinIO bucket 'raw'
    2. Loads the trained BentoML model
    3. Makes predictions on the ground truth features
    4. Computes evaluation metrics (MAE, RMSE, R², etc.)
    5. Shows comparison between predictions and actual values
    """
    import bentoml
    import numpy as np
    from io import BytesIO
    import pandas as pd
    from services.ingestion import DataLoader
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    isa_type = ISAType(isa)
    target_type = TargetType(target)

    typer.echo(f"\n{'='*80}")
    typer.echo(f"Ground Truth Evaluation: {isa}/{target}")
    typer.echo(f"{'='*80}\n")

    # Step 1: Load ground truth data from MinIO
    typer.echo("[1/4] Loading ground truth data from MinIO...")
    loader = DataLoader()

    try:
        # List all ground truth files for this ISA
        objects = loader.minio.list_objects(
            bucket_name="raw",
            prefix=f"{isa}/",
            recursive=True,
        )

        gt_files = [obj for obj in objects if "ground_truth" in obj.object_name and obj.object_name.endswith(".csv")]

        if not gt_files:
            typer.echo(f"✗ No ground truth files found for ISA '{isa}' in bucket 'raw'", err=True)
            typer.echo(f"  Run aggregation first: slidex-ml aggregate {isa}", err=True)
            raise typer.Exit(1)

        # Use the most recent ground truth file
        gt_file = sorted(gt_files, key=lambda x: x.last_modified, reverse=True)[0]
        typer.echo(f"  Using: {gt_file.object_name}")

        # Load CSV from MinIO
        response = loader.minio.get_object(
            bucket_name="raw",
            object_name=gt_file.object_name,
        )
        data = response.read()
        response.close()
        response.release_conn()

        df = pd.read_csv(BytesIO(data))
        typer.echo(f"  ✓ Loaded {len(df)} samples")

    except Exception as e:
        typer.echo(f"✗ Failed to load ground truth data: {e}", err=True)
        raise typer.Exit(1)

    # Step 2: Load model from BentoML first (to get feature names)
    typer.echo("\n[2/4] Loading model from BentoML...")
    model_name = f"slidex-{isa}-{target.lower()}"
    model_tag = f"{model_name}:{model_version}" if model_version else f"{model_name}:latest"

    try:
        bento_model = bentoml.sklearn.get(model_tag)
        model = bentoml.sklearn.load_model(bento_model.tag)
        typer.echo(f"  ✓ Loaded model: {bento_model.tag}")

        # Get model metadata
        metadata = bento_model.info.metadata
        if metadata:
            typer.echo(f"  Model type: {metadata.get('model_type', 'unknown')}")
            typer.echo(f"  Training MAE: {metadata.get('mae', 0):.4f}")
            typer.echo(f"  Training R²: {metadata.get('r2', 0):.4f}")

        # Get feature names from model metadata
        if metadata and 'feature_names' in metadata:
            expected_features = metadata['feature_names']
            typer.echo(f"  Model expects {len(expected_features)} features")
        else:
            typer.echo(f"✗ Model metadata missing feature names", err=True)
            raise typer.Exit(1)

    except bentoml.exceptions.NotFound:
        typer.echo(f"✗ Model not found: {model_tag}", err=True)
        typer.echo(f"  Train the model first: slidex-ml train {isa} --target {target}", err=True)
        raise typer.Exit(1)
    except Exception as e:
        typer.echo(f"✗ Failed to load model: {e}", err=True)
        raise typer.Exit(1)

    # Step 3: Prepare features and target using model's feature names
    typer.echo("\n[3/4] Preparing features and target...")
    if target not in df.columns:
        typer.echo(f"✗ Target '{target}' not found in ground truth data", err=True)
        typer.echo(f"  Available columns: {', '.join(df.columns[:10])}...", err=True)
        raise typer.Exit(1)

    # Get actual values
    y_true = df[target].values

    # Select only the features that the model was trained on
    missing_features = [f for f in expected_features if f not in df.columns]
    if missing_features:
        typer.echo(f"✗ Missing features in ground truth data:", err=True)
        typer.echo(f"  {', '.join(missing_features[:5])}{'...' if len(missing_features) > 5 else ''}", err=True)
        raise typer.Exit(1)

    X = df[expected_features]
    typer.echo(f"  ✓ {len(expected_features)} features, {len(y_true)} samples")

    # Step 4: Make predictions and evaluate
    typer.echo("\n[4/4] Making predictions and evaluating...")
    try:
        y_pred = model.predict(X)

        # Compute metrics
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100

        # Relative error
        rel = 1.0 - (mae / (np.mean(np.abs(y_true)) + 1e-10))

        typer.echo(f"\n{'='*80}")
        typer.echo(f"EVALUATION RESULTS")
        typer.echo(f"{'='*80}")
        typer.echo(f"  MAE (Mean Absolute Error):    {mae:,.2f}")
        typer.echo(f"  RMSE (Root Mean Squared Err): {rmse:,.2f}")
        typer.echo(f"  R² Score:                     {r2:.4f}")
        typer.echo(f"  MAPE (Mean Abs % Error):      {mape:.2f}%")
        typer.echo(f"  REL (Relative Accuracy):      {rel:.4f}")
        typer.echo(f"{'='*80}")

        # Show sample predictions
        typer.echo(f"\nSample Predictions (first 10):")
        typer.echo(f"{'Actual':<15} {'Predicted':<15} {'Error':<15} {'Error %'}")
        typer.echo(f"{'-'*60}")
        for i in range(min(10, len(y_true))):
            error = y_pred[i] - y_true[i]
            error_pct = (error / (y_true[i] + 1e-10)) * 100
            typer.echo(f"{y_true[i]:<15.2f} {y_pred[i]:<15.2f} {error:<15.2f} {error_pct:>7.2f}%")

        if len(y_true) > 10:
            typer.echo(f"  ... and {len(y_true) - 10} more samples")

        typer.echo(f"\n{'='*80}")
        typer.echo(f"✓ Evaluation completed successfully!")
        typer.echo(f"{'='*80}\n")

    except Exception as e:
        typer.echo(f"✗ Prediction failed: {e}", err=True)
        import traceback
        traceback.print_exc()
        raise typer.Exit(1)


def main():
    """Entry point."""
    app()


if __name__ == "__main__":
    main()
