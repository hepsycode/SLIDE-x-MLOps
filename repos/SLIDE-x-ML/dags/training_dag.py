"""SLIDE-x-ML Model Training DAG.

This DAG handles single-target model training:
1. Loading train/val/test splits
2. Iterating over all valid targets for the ISA
3. AutoML training with 35+ model types per target
4. Model comparison and best-model selection per target
5. Registration: one model per ISA/target (e.g. slidex-arm-clockCycles)
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.empty import EmptyOperator

default_args = {
    "owner": "slidex-ml",
    "depends_on_past": False,
    "email_on_failure": True,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}


def load_splits(**context):
    """Load train/val/test splits."""
    from services.ingestion import DataLoader
    from config.settings import ISAType

    isa = context["params"].get("isa")
    version = context["params"].get("version", "latest")

    loader = DataLoader()

    # Find split data
    datasets = loader.list_datasets(isa=ISAType(isa) if isa else None)
    splits = [d for d in datasets if "/splits/" in d["object_path"]]

    if version != "latest":
        splits = [d for d in splits if d.get("version") == version]

    context["ti"].xcom_push(key="split_datasets", value=splits)
    return len(splits)


def train_all_targets(**context):
    """Train all valid targets for the ISA.

    For each target, trains all model types and selects the best.
    Each model is registered as slidex-{isa}-{target}.
    """
    from services.ingestion import DataLoader
    from services.training import AutoMLTrainer
    from services.validation import DataCleaner
    from config.settings import (
        ISAType,
        ModelType,
        TargetType,
        get_targets_for_isa,
        validate_target_for_isa,
    )

    splits = context["ti"].xcom_pull(key="split_datasets", task_ids="load_splits")
    isa_param = context["params"].get("isa")
    target_param = context["params"].get("target")  # Optional single target
    model_types_param = context["params"].get("model_types")

    loader = DataLoader()
    trainer = AutoMLTrainer()
    cleaner = DataCleaner()

    # Parse model types
    if model_types_param:
        model_types = [ModelType(m) for m in model_types_param]
    else:
        model_types = list(ModelType)

    all_results = []

    # Group splits by ISA
    isa_splits = {}
    for s in splits:
        isa = s.get("isa", "unknown")
        if isa not in isa_splits:
            isa_splits[isa] = []
        isa_splits[isa].append(s)

    for isa_name, isa_data in isa_splits.items():
        if isa_param and isa_name != isa_param:
            continue

        isa_type = ISAType(isa_name)

        # Determine targets to train
        if target_param:
            targets = [TargetType(target_param)]
        else:
            targets = get_targets_for_isa(isa_type)

        # Load train and val splits
        train_split = next((s for s in isa_data if "_train.parquet" in s["object_path"]), None)
        val_split = next((s for s in isa_data if "_val.parquet" in s["object_path"]), None)

        if not train_split:
            continue

        df_train = loader.load_parquet(train_split["object_path"])
        df_val = loader.load_parquet(val_split["object_path"]) if val_split else None

        # Train each target independently
        for target_type in targets:
            if not validate_target_for_isa(isa_type, target_type):
                continue

            if target_type.value not in df_train.columns:
                continue

            # Split features from single target (excludes ALL target columns)
            X_train, y_train = cleaner.split_features_target(df_train, target_type, isa_type)

            X_val, y_val = None, None
            if df_val is not None and target_type.value in df_val.columns:
                X_val, y_val = cleaner.split_features_target(df_val, target_type, isa_type)

            # Train all models for this target
            results = trainer.train_all_models(
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                isa=isa_type,
                target=target_type,
                model_types=model_types,
            )

            # Convert to serializable format
            for r in results:
                all_results.append({
                    "isa": isa_name,
                    "target": target_type.value,
                    "model_type": r.model_type,
                    "metrics": r.metrics,
                    "cv_mean": r.cv_mean,
                    "cv_std": r.cv_std,
                    "training_time": r.training_time,
                    "mlflow_run_id": r.mlflow_run_id,
                })

    context["ti"].xcom_push(key="training_results", value=all_results)
    return len(all_results)


def compare_and_select(**context):
    """Compare models and select best per ISA/target combination."""
    import pandas as pd

    results = context["ti"].xcom_pull(key="training_results", task_ids="train_all_targets")

    df = pd.DataFrame(results)

    # Select best model per ISA + target combination
    best_models = []
    for (isa, target), group in df.groupby(["isa", "target"]):
        best_idx = group["metrics"].apply(lambda x: x.get("mae", float("inf"))).idxmin()
        best = group.loc[best_idx].to_dict()
        best_models.append(best)

    context["ti"].xcom_push(key="best_models", value=best_models)
    return len(best_models)


def register_models(**context):
    """Register best models in MLflow (one per ISA/target)."""
    from services.training import ModelRegistry
    from config.settings import ISAType, TargetType

    best_models = context["ti"].xcom_pull(key="best_models", task_ids="compare_select")

    registry = ModelRegistry()

    registered = []
    for model in best_models:
        if not model.get("mlflow_run_id"):
            continue

        isa = ISAType(model["isa"])
        target_type = TargetType(model["target"])

        version = registry.register_model(
            run_id=model["mlflow_run_id"],
            isa=isa,
            target=target_type,
            description=f"AutoML best model: {model['model_type']}",
        )

        registered.append({
            "isa": model["isa"],
            "target": model["target"],
            "model_type": model["model_type"],
            "version": version,
            "metrics": model["metrics"],
            "registered_name": f"slidex-{model['isa']}-{model['target']}",
        })

    context["ti"].xcom_push(key="registered_models", value=registered)
    return len(registered)


with DAG(
    dag_id="slidex_training",
    default_args=default_args,
    description="SLIDE-x-ML single-target model training pipeline",
    schedule_interval=None,
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["slidex", "training", "automl", "single-target"],
    params={
        "isa": None,
        "version": "latest",
        "target": None,  # None = train ALL targets for the ISA
        "model_types": None,
    },
) as dag:

    start = EmptyOperator(task_id="start")

    load = PythonOperator(
        task_id="load_splits",
        python_callable=load_splits,
        provide_context=True,
    )

    train_task = PythonOperator(
        task_id="train_all_targets",
        python_callable=train_all_targets,
        provide_context=True,
    )

    compare = PythonOperator(
        task_id="compare_select",
        python_callable=compare_and_select,
        provide_context=True,
    )

    register = PythonOperator(
        task_id="register_models",
        python_callable=register_models,
        provide_context=True,
    )

    end = EmptyOperator(task_id="end")

    start >> load >> train_task >> compare >> register >> end
