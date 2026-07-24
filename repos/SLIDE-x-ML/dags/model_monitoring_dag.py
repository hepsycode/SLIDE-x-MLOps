"""Model Monitoring DAG for SLIDE-x-ML.

Scheduled pipeline to monitor model degradation and trigger retraining.
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator

from config.settings import ISAType, TargetType
from services.ingestion import DataLoader
from services.training.incremental import IncrementalTrainer
from services.training.registry import ModelRegistry


default_args = {
    "owner": "slidex-ml",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


def check_new_data(**context):
    """Check if new data is available for monitoring."""
    isa = context["params"]["isa"]
    isa_type = ISAType(isa)

    loader = DataLoader()
    datasets = loader.list_datasets(isa=isa_type, stage="features")

    # Get datasets from last 7 days
    from datetime import datetime, timedelta

    cutoff_date = datetime.now() - timedelta(days=7)
    recent_datasets = [
        d
        for d in datasets
        if datetime.fromisoformat(d.get("last_modified", "1970-01-01")) > cutoff_date
    ]

    if not recent_datasets:
        print(f"No new data found for {isa} in last 7 days")
        return "skip_monitoring"

    # Store latest dataset path in XCom
    latest_dataset = max(recent_datasets, key=lambda d: d.get("last_modified", ""))
    context["task_instance"].xcom_push(key="new_dataset_path", value=latest_dataset["object_path"])

    print(f"Found new dataset: {latest_dataset['object_path']}")
    return "check_degradation"


def check_model_degradation(**context):
    """Check for model performance degradation."""
    isa = context["params"]["isa"]
    target = context["params"]["target"]
    degradation_threshold = context["params"].get("degradation_threshold", 0.10)

    isa_type = ISAType(isa)
    target_type = TargetType(target)

    # Get new dataset path from previous task
    new_dataset_path = context["task_instance"].xcom_pull(
        task_ids="check_new_data", key="new_dataset_path"
    )

    if not new_dataset_path:
        print("No new dataset path found")
        return "skip_retraining"

    # Check if retraining is needed
    trainer = IncrementalTrainer()
    should_retrain, metrics = trainer.should_retrain(
        isa=isa_type,
        target=target_type,
        new_dataset_path=new_dataset_path,
        performance_threshold=degradation_threshold,
    )

    # Store metrics in XCom
    context["task_instance"].xcom_push(key="degradation_metrics", value=metrics)

    print(f"Degradation check results:")
    print(f"  MAE degradation: {metrics.get('mae_degradation_pct', 0):.2f}%")
    print(f"  R² degradation: {metrics.get('r2_degradation_pct', 0):.2f}%")
    print(f"  Should retrain: {should_retrain}")

    if should_retrain:
        return "trigger_retraining"
    else:
        return "skip_retraining"


def trigger_incremental_retraining(**context):
    """Trigger incremental retraining with historical + new data."""
    isa = context["params"]["isa"]
    target = context["params"]["target"]
    profile = context["params"].get("profile", "all")
    max_historical = context["params"].get("max_historical_datasets", 5)

    isa_type = ISAType(isa)
    target_type = TargetType(target)

    # Get new dataset path from XCom
    new_dataset_path = context["task_instance"].xcom_pull(
        task_ids="check_new_data", key="new_dataset_path"
    )

    print(f"Starting incremental retraining for {isa}/{target}")
    print(f"New dataset: {new_dataset_path}")
    print(f"Profile: {profile}")

    # Train models
    trainer = IncrementalTrainer()
    results = trainer.train_incremental(
        isa=isa_type,
        target=target_type,
        new_dataset_path=new_dataset_path,
        max_historical=max_historical,
        profile=profile,
    )

    # Get best model
    if results:
        best_result = min(results, key=lambda r: r.metrics["mae"])

        print(f"Best model: {best_result.model_type}")
        print(f"  MAE: {best_result.metrics['mae']:.4f}")
        print(f"  R²: {best_result.metrics['r2']:.4f}")
        print(f"  NRMSE: {best_result.metrics['nrmse']:.4f}")

        # Store best model info in XCom
        context["task_instance"].xcom_push(
            key="best_model",
            value={
                "model_type": best_result.model_type,
                "metrics": best_result.metrics,
                "mlflow_run_id": best_result.mlflow_run_id,
            },
        )
    else:
        raise RuntimeError("No models were trained successfully")


def promote_best_model(**context):
    """Promote best model to Production stage."""
    isa = context["params"]["isa"]
    target = context["params"]["target"]

    isa_type = ISAType(isa)
    target_type = TargetType(target)

    # Get best model info from XCom
    best_model_info = context["task_instance"].xcom_pull(
        task_ids="trigger_retraining", key="best_model"
    )

    if not best_model_info:
        print("No best model info found")
        return

    mlflow_run_id = best_model_info["mlflow_run_id"]

    print(f"Promoting model to Production:")
    print(f"  Model: {best_model_info['model_type']}")
    print(f"  MAE: {best_model_info['metrics']['mae']:.4f}")
    print(f"  Run ID: {mlflow_run_id}")

    # Register and promote model
    registry = ModelRegistry()

    # Register model from run
    import mlflow

    model_uri = f"runs:/{mlflow_run_id}/model"
    model_name = f"slidex-{isa}-{target}"

    try:
        model_version = mlflow.register_model(model_uri, model_name)
        print(f"Registered model version: {model_version.version}")

        # Promote to Production
        client = mlflow.tracking.MlflowClient()
        client.transition_model_version_stage(
            name=model_name,
            version=model_version.version,
            stage="Production",
            archive_existing_versions=True,
        )

        print(f"✓ Model promoted to Production (version {model_version.version})")

    except Exception as e:
        print(f"Failed to promote model: {e}")
        raise


def send_monitoring_report(**context):
    """Send monitoring report with degradation metrics."""
    isa = context["params"]["isa"]
    target = context["params"]["target"]

    # Get degradation metrics from XCom
    metrics = context["task_instance"].xcom_pull(
        task_ids="check_degradation", key="degradation_metrics"
    )

    if not metrics:
        print("No metrics found")
        return

    print("=" * 80)
    print(f"Model Monitoring Report: {isa}/{target}")
    print("=" * 80)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Current MAE: {metrics.get('current_mae', 'N/A'):.4f}")
    print(f"Baseline MAE: {metrics.get('baseline_mae', 'N/A'):.4f}")
    print(f"MAE Degradation: {metrics.get('mae_degradation_pct', 0):.2f}%")
    print(f"Current R²: {metrics.get('current_r2', 'N/A'):.4f}")
    print(f"Baseline R²: {metrics.get('baseline_r2', 'N/A'):.4f}")
    print(f"R² Degradation: {metrics.get('r2_degradation_pct', 0):.2f}%")
    print(f"Should Retrain: {metrics.get('should_retrain', False)}")
    print("=" * 80)

    # TODO: Send email/Slack notification with report


# Create DAG
with DAG(
    "slidex_model_monitoring",
    default_args=default_args,
    description="Monitor model performance and trigger retraining when degradation is detected",
    schedule_interval="@weekly",  # Run weekly by default
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["slidex", "monitoring", "mlops"],
    params={
        "isa": "arm",
        "target": "clockCycles",
        "degradation_threshold": 0.10,  # 10% degradation threshold
        "profile": "all",  # Training profile
        "max_historical_datasets": 5,
    },
) as dag:

    # Start
    start = EmptyOperator(task_id="start")

    # Check for new data
    check_data = BranchPythonOperator(
        task_id="check_new_data",
        python_callable=check_new_data,
    )

    # Check model degradation
    check_degradation = BranchPythonOperator(
        task_id="check_degradation",
        python_callable=check_model_degradation,
    )

    # Trigger retraining
    trigger_retrain = PythonOperator(
        task_id="trigger_retraining",
        python_callable=trigger_incremental_retraining,
    )

    # Promote model
    promote_model = PythonOperator(
        task_id="promote_model",
        python_callable=promote_best_model,
    )

    # Send report
    send_report = PythonOperator(
        task_id="send_report",
        python_callable=send_monitoring_report,
        trigger_rule="none_failed",  # Run even if retraining was skipped
    )

    # Skip nodes
    skip_monitoring = EmptyOperator(task_id="skip_monitoring")
    skip_retraining = EmptyOperator(task_id="skip_retraining")

    # End
    end = EmptyOperator(task_id="end", trigger_rule="none_failed")

    # Define workflow
    start >> check_data
    check_data >> [check_degradation, skip_monitoring]
    check_degradation >> [trigger_retrain, skip_retraining]
    trigger_retrain >> promote_model >> send_report
    skip_retraining >> send_report
    skip_monitoring >> end
    send_report >> end
