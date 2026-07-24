"""SLIDE-x-ML Data Ingestion DAG.

This DAG handles:
1. Raw CSV file ingestion from SLIDE-x simulation outputs
2. ISA detection and metadata extraction
3. Parquet conversion and upload to MinIO
4. Data quality validation
5. Lineage registration in PostgreSQL
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.empty import EmptyOperator

default_args = {
    "owner": "slidex-ml",
    "depends_on_past": False,
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


def ingest_csv_files(**context):
    """Ingest CSV files from source directory."""
    from services.ingestion import DataLoader

    source_path = context["params"].get("source_path", "/data/raw")
    isa = context["params"].get("isa")
    version = context["params"].get("version")

    loader = DataLoader()
    results = loader.ingest_directory(source_path, isa=isa, version=version)

    # Push results for downstream tasks
    context["ti"].xcom_push(key="ingestion_results", value=results)

    return len([r for r in results if r.get("status") == "success"])


def validate_data_quality(**context):
    """Run data quality checks on ingested data."""
    from services.validation import QualityChecker
    from services.ingestion import DataLoader
    from config.settings import ISAType

    results = context["ti"].xcom_pull(key="ingestion_results", task_ids="ingest_files")

    loader = DataLoader()
    checker = QualityChecker()

    quality_reports = []
    for result in results:
        if result.get("status") != "success":
            continue

        # Load and validate
        df = loader.load_parquet(result["object_path"])
        isa = ISAType(result["isa"]) if result["isa"] else None
        report = checker.run_all_checks(df, isa=isa, version=result.get("version"))

        quality_reports.append(report.to_dict())

    context["ti"].xcom_push(key="quality_reports", value=quality_reports)

    # Check if all passed
    all_passed = all(r.get("passed", False) for r in quality_reports)
    return all_passed


def clean_and_transform(**context):
    """Clean and transform ingested data."""
    from services.validation import DataCleaner
    from services.ingestion import DataLoader
    from config.settings import ISAType

    results = context["ti"].xcom_pull(key="ingestion_results", task_ids="ingest_files")

    loader = DataLoader()
    cleaner = DataCleaner()

    cleaned_paths = []
    for result in results:
        if result.get("status") != "success":
            continue

        # Load, clean, and save
        df = loader.load_parquet(result["object_path"])
        isa = ISAType(result["isa"]) if result["isa"] else None

        df_cleaned = cleaner.clean(df, isa=isa)

        # Save cleaned data
        cleaned_path = result["object_path"].replace("/raw/", "/cleaned/")
        loader._upload_parquet(df_cleaned, cleaned_path)

        cleaned_paths.append({
            "raw_path": result["object_path"],
            "cleaned_path": cleaned_path,
            "isa": result["isa"],
            "version": result["version"],
            "rows_before": result["row_count"],
            "rows_after": len(df_cleaned),
        })

    context["ti"].xcom_push(key="cleaned_paths", value=cleaned_paths)
    return len(cleaned_paths)


with DAG(
    dag_id="slidex_ingestion",
    default_args=default_args,
    description="SLIDE-x-ML data ingestion pipeline",
    schedule_interval=None,  # Manual trigger
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["slidex", "ingestion"],
    params={
        "source_path": "/data/raw",
        "isa": None,
        "version": None,
    },
) as dag:

    start = EmptyOperator(task_id="start")

    ingest = PythonOperator(
        task_id="ingest_files",
        python_callable=ingest_csv_files,
        provide_context=True,
    )

    validate = PythonOperator(
        task_id="validate_quality",
        python_callable=validate_data_quality,
        provide_context=True,
    )

    clean = PythonOperator(
        task_id="clean_transform",
        python_callable=clean_and_transform,
        provide_context=True,
    )

    end = EmptyOperator(task_id="end")

    start >> ingest >> validate >> clean >> end
