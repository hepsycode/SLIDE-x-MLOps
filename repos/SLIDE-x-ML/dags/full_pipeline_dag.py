"""SLIDE-x-ML Full Pipeline DAG.

Orchestrates the complete single-target MLOps pipeline:
1. Data Ingestion
2. Data Validation & Cleaning
3. Feature Engineering
4. Data Splitting
5. Model Training (one model per target)
6. Model Evaluation (per target)
7. Model Registration (slidex-{isa}-{target})

When target=None (default), trains ALL valid targets for the ISA:
- SW ISAs (arm, atmega, leon3, riscv, thumb) -> 5 targets each
- HW ISA (artix7) -> 9 targets
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

default_args = {
    "owner": "slidex-ml",
    "depends_on_past": False,
    "email_on_failure": True,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}


def validate_params(**context):
    """Validate pipeline parameters."""
    params = context["params"]

    isa = params.get("isa")
    source_path = params.get("source_path")

    if not source_path:
        raise ValueError("source_path is required")

    return {
        "isa": isa,
        "source_path": source_path,
        "target": params.get("target"),  # None = all targets
        "version": params.get("version"),
    }


def prepare_ingestion_conf(**context):
    """Prepare configuration for ingestion DAG."""
    params = context["ti"].xcom_pull(key="return_value", task_ids="validate_params")
    return {
        "source_path": params["source_path"],
        "isa": params["isa"],
        "version": params["version"],
    }


def prepare_feature_conf(**context):
    """Prepare configuration for feature engineering DAG."""
    params = context["ti"].xcom_pull(key="return_value", task_ids="validate_params")
    return {
        "isa": params["isa"],
        "version": params["version"] or "latest",
        "target": params["target"],  # Passed through but not used by feature DAG
    }


def prepare_training_conf(**context):
    """Prepare configuration for training DAG.

    target=None triggers training for ALL valid targets.
    """
    params = context["ti"].xcom_pull(key="return_value", task_ids="validate_params")
    return {
        "isa": params["isa"],
        "version": params["version"] or "latest",
        "target": params["target"],  # None = train all targets
        "model_types": None,  # Train all model types
    }


def prepare_evaluation_conf(**context):
    """Prepare configuration for evaluation DAG.

    target=None triggers evaluation for ALL valid targets.
    """
    params = context["ti"].xcom_pull(key="return_value", task_ids="validate_params")
    return {
        "isa": params["isa"],
        "version": params["version"] or "latest",
        "target": params["target"],  # None = evaluate all targets
    }


def generate_summary(**context):
    """Generate pipeline execution summary."""
    from config.settings import ISAType, get_targets_for_isa

    params = context["params"]
    isa = params.get("isa")
    target = params.get("target")

    if isa:
        isa_type = ISAType(isa)
        if target:
            trained_targets = [target]
        else:
            trained_targets = [t.value for t in get_targets_for_isa(isa_type)]
    else:
        trained_targets = []

    summary = {
        "pipeline_run": datetime.utcnow().isoformat(),
        "isa": isa,
        "target_mode": "single" if target else "all",
        "trained_targets": trained_targets,
        "num_models": len(trained_targets),
        "model_names": [f"slidex-{isa}-{t}" for t in trained_targets],
        "status": "completed",
    }

    print("=" * 60)
    print("SLIDE-x-ML Full Pipeline Summary")
    print("=" * 60)
    print(f"ISA:          {isa}")
    print(f"Target mode:  {'single' if target else 'all'}")
    print(f"Models:       {len(trained_targets)}")
    for name in summary["model_names"]:
        print(f"  - {name}")
    print("=" * 60)

    return summary


with DAG(
    dag_id="slidex_full_pipeline",
    default_args=default_args,
    description="SLIDE-x-ML complete single-target MLOps pipeline",
    schedule_interval=None,  # Manual trigger only
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["slidex", "pipeline", "full", "single-target"],
    params={
        "source_path": "/data/raw",
        "isa": None,
        "version": None,
        "target": None,  # None = train all targets for the ISA
    },
) as dag:

    start = EmptyOperator(task_id="start")

    validate = PythonOperator(
        task_id="validate_params",
        python_callable=validate_params,
        provide_context=True,
    )

    # Prepare configurations
    prep_ingestion = PythonOperator(
        task_id="prep_ingestion_conf",
        python_callable=prepare_ingestion_conf,
        provide_context=True,
    )

    prep_features = PythonOperator(
        task_id="prep_feature_conf",
        python_callable=prepare_feature_conf,
        provide_context=True,
    )

    prep_training = PythonOperator(
        task_id="prep_training_conf",
        python_callable=prepare_training_conf,
        provide_context=True,
    )

    prep_evaluation = PythonOperator(
        task_id="prep_evaluation_conf",
        python_callable=prepare_evaluation_conf,
        provide_context=True,
    )

    # Trigger sub-DAGs
    trigger_ingestion = TriggerDagRunOperator(
        task_id="trigger_ingestion",
        trigger_dag_id="slidex_ingestion",
        conf="{{ ti.xcom_pull(task_ids='prep_ingestion_conf') }}",
        wait_for_completion=True,
        poke_interval=30,
    )

    trigger_features = TriggerDagRunOperator(
        task_id="trigger_features",
        trigger_dag_id="slidex_feature_engineering",
        conf="{{ ti.xcom_pull(task_ids='prep_feature_conf') }}",
        wait_for_completion=True,
        poke_interval=30,
    )

    trigger_training = TriggerDagRunOperator(
        task_id="trigger_training",
        trigger_dag_id="slidex_training",
        conf="{{ ti.xcom_pull(task_ids='prep_training_conf') }}",
        wait_for_completion=True,
        poke_interval=60,
    )

    trigger_evaluation = TriggerDagRunOperator(
        task_id="trigger_evaluation",
        trigger_dag_id="slidex_evaluation",
        conf="{{ ti.xcom_pull(task_ids='prep_evaluation_conf') }}",
        wait_for_completion=True,
        poke_interval=30,
    )

    summary = PythonOperator(
        task_id="generate_summary",
        python_callable=generate_summary,
        provide_context=True,
    )

    end = EmptyOperator(task_id="end")

    # Define pipeline flow
    start >> validate

    validate >> prep_ingestion >> trigger_ingestion
    validate >> prep_features
    validate >> prep_training
    validate >> prep_evaluation

    trigger_ingestion >> trigger_features >> trigger_training >> trigger_evaluation

    trigger_evaluation >> summary >> end
