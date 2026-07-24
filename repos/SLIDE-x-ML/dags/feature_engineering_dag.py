"""SLIDE-x-ML Feature Engineering DAG.

This DAG handles:
1. Loading cleaned data from MinIO
2. Computing derived features
3. Feature selection and importance scoring
4. Feast feature store materialization
5. Train/val/test splitting
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.empty import EmptyOperator

default_args = {
    "owner": "slidex-ml",
    "depends_on_past": False,
    "email_on_failure": True,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


def load_cleaned_data(**context):
    """Load cleaned data for feature engineering."""
    from services.ingestion import DataLoader
    from config.settings import ISAType

    isa = context["params"].get("isa")
    version = context["params"].get("version", "latest")

    loader = DataLoader()

    # Find cleaned data
    datasets = loader.list_datasets(isa=ISAType(isa) if isa else None)
    cleaned = [d for d in datasets if "/cleaned/" in d["object_path"]]

    if version != "latest":
        cleaned = [d for d in cleaned if d.get("version") == version]

    context["ti"].xcom_push(key="cleaned_datasets", value=cleaned)
    return len(cleaned)


def compute_features(**context):
    """Compute derived features."""
    from services.ingestion import DataLoader
    from services.feature_engineering import FeatureEngineer
    from config.settings import ISAType

    cleaned = context["ti"].xcom_pull(key="cleaned_datasets", task_ids="load_data")

    loader = DataLoader()
    engineer = FeatureEngineer()

    feature_paths = []
    for dataset in cleaned:
        df = loader.load_parquet(dataset["object_path"])
        isa = ISAType(dataset["isa"]) if dataset["isa"] else None

        # Compute all derived features
        df_features = engineer.compute_all_features(df, isa=isa)

        # Save to features bucket
        feature_path = dataset["object_path"].replace("/cleaned/", "/features/")
        loader._upload_parquet(df_features, feature_path)

        feature_paths.append({
            "source_path": dataset["object_path"],
            "feature_path": feature_path,
            "isa": dataset["isa"],
            "version": dataset["version"],
            "num_features": len(df_features.columns),
        })

    context["ti"].xcom_push(key="feature_paths", value=feature_paths)
    return len(feature_paths)


def select_features(**context):
    """Perform feature selection."""
    from services.ingestion import DataLoader
    from services.feature_engineering import FeatureSelector
    from services.validation import DataCleaner
    from config.settings import ISAType, TargetType

    feature_paths = context["ti"].xcom_pull(key="feature_paths", task_ids="compute_features")
    target = context["params"].get("target", "clockCycles")

    loader = DataLoader()
    selector = FeatureSelector()
    cleaner = DataCleaner()

    selection_results = []
    for fp in feature_paths:
        df = loader.load_parquet(fp["feature_path"])
        isa = ISAType(fp["isa"]) if fp["isa"] else None

        # Split features and target
        target_type = TargetType(target)
        X, y = cleaner.split_features_targets(df, [target_type], isa=isa)

        if target_type.value not in df.columns:
            continue

        y_series = y[target_type.value]

        # Select features
        selected, importance = selector.select_features(
            X, y_series,
            method="combined",
            remove_correlated=True,
        )

        selection_results.append({
            "isa": fp["isa"],
            "version": fp["version"],
            "target": target,
            "selected_features": selected,
            "num_selected": len(selected),
            "importance": importance.head(20).to_dict(),
        })

    context["ti"].xcom_push(key="selection_results", value=selection_results)
    return len(selection_results)


def split_data(**context):
    """Split data into train/val/test sets."""
    from services.ingestion import DataLoader
    from services.feature_engineering import DataSplitter
    from config.settings import ISAType

    feature_paths = context["ti"].xcom_pull(key="feature_paths", task_ids="compute_features")

    loader = DataLoader()
    splitter = DataSplitter()

    split_results = []
    for fp in feature_paths:
        df = loader.load_parquet(fp["feature_path"])
        isa = ISAType(fp["isa"]) if fp["isa"] else None

        # Perform split
        result = splitter.split_and_save(
            df,
            isa=isa,
            version=fp["version"],
        )

        # Save splits
        base_path = fp["feature_path"].replace("/features/", "/splits/")
        for split_name, split_df in result["splits"].items():
            split_path = base_path.replace(".parquet", f"_{split_name}.parquet")
            loader._upload_parquet(split_df, split_path)

        split_results.append({
            "isa": fp["isa"],
            "version": fp["version"],
            "metadata": result["metadata"],
        })

    context["ti"].xcom_push(key="split_results", value=split_results)
    return len(split_results)


with DAG(
    dag_id="slidex_feature_engineering",
    default_args=default_args,
    description="SLIDE-x-ML feature engineering pipeline",
    schedule_interval=None,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["slidex", "features"],
    params={
        "isa": None,
        "version": "latest",
        "target": "clockCycles",
    },
) as dag:

    start = EmptyOperator(task_id="start")

    load = PythonOperator(
        task_id="load_data",
        python_callable=load_cleaned_data,
        provide_context=True,
    )

    compute = PythonOperator(
        task_id="compute_features",
        python_callable=compute_features,
        provide_context=True,
    )

    select = PythonOperator(
        task_id="select_features",
        python_callable=select_features,
        provide_context=True,
    )

    split = PythonOperator(
        task_id="split_data",
        python_callable=split_data,
        provide_context=True,
    )

    end = EmptyOperator(task_id="end")

    start >> load >> compute >> select >> split >> end
