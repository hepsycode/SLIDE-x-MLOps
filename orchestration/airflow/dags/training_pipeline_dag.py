"""
SLIDE-x MLOps - Training Pipeline DAG

Orchestrates the full ML training pipeline for a given ISA:
  1. Aggregate raw simulation data (from SLIDE-x outputs)
  2. Run full-pipeline: merge CSVs, upload to MinIO, split, train, evaluate GT, generate reports

Trigger manually from Airflow UI with parameters:
  - isa: ISA identifier (arm, atmega, leon3, riscv, thumb, artix7)
  - profile: Training profile (quick, boosting, ensemble, linear, all)
  - target: Single target metric (leave empty for all targets)

Prerequisites:
  - SLIDE-x simulations must be completed (raw data in slidex-ingestion container)
  - All infrastructure services must be running (postgres, minio, redis, mlflow)
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator

default_args = {
    "owner": "slidex",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="slidex_training_pipeline",
    default_args=default_args,
    description="Full ML training pipeline: aggregate data, train models, evaluate, generate reports",
    schedule_interval=None,
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["slidex", "mlops", "training"],
    params={
        "isa": Param(
            default="leon3",
            type="string",
            enum=["arm", "atmega", "leon3", "riscv", "thumb", "artix7"],
            description="ISA architecture to train models for",
        ),
        "profile": Param(
            default="quick",
            type="string",
            enum=["quick", "boosting", "ensemble", "linear", "all"],
            description="Training profile: quick (3 models), boosting (4), ensemble (3), linear (4), all (8+)",
        ),
        "target": Param(
            default="",
            type="string",
            description="Single target metric (leave empty to train ALL targets for the ISA)",
        ),
    },
) as dag:

    aggregate = BashOperator(
        task_id="aggregate",
        bash_command=(
            'docker exec slidex-ml slidex-ml aggregate {{ params.isa }}'
        ),
        doc="Aggregate raw SLIDE-x simulation outputs into train_test and ground_truth CSVs",
    )

    full_pipeline = BashOperator(
        task_id="full_pipeline",
        bash_command=(
            'docker exec slidex-ml slidex-ml full-pipeline {{ params.isa }} '
            '--profile {{ params.profile }}'
            '{% if params.target %} --target {{ params.target }}{% endif %}'
        ),
        doc="Run the complete ML pipeline: merge, upload, split, train, evaluate GT, generate reports",
        execution_timeout=timedelta(hours=6),
    )

    aggregate >> full_pipeline
