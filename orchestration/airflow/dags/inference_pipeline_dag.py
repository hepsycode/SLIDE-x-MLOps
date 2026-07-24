"""
SLIDE-x MLOps - Inference Pipeline DAG

Runs batch inference on new data using trained models.

Trigger manually from Airflow UI with parameters:
  - isa: ISA identifier (arm, atmega, leon3, riscv, thumb, artix7)
  - targets: Comma-separated target metrics (e.g., "clockCycles" or "text,data,bss")
  - features_csv: Path to the input features CSV file (inside slidex-ml container)
  - output_dir: Directory for inference results (inside slidex-ml container)
  - model_version: Specific model version (leave empty for latest)

Prerequisites:
  - Models must be trained and available in MLflow/BentoML
  - Input features CSV must be accessible in the slidex-ml container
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
    dag_id="slidex_inference_pipeline",
    default_args=default_args,
    description="Batch inference pipeline: run predictions on new data using trained models",
    schedule_interval=None,
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["slidex", "mlops", "inference"],
    params={
        "isa": Param(
            default="leon3",
            type="string",
            enum=["arm", "atmega", "leon3", "riscv", "thumb", "artix7"],
            description="ISA architecture for inference",
        ),
        "targets": Param(
            default="clockCycles",
            type="string",
            description="Comma-separated target metrics (e.g., 'clockCycles' or 'text,data,bss,clockCycles,assemblyInstr')",
        ),
        "features_csv": Param(
            default="/app/data/features.csv",
            type="string",
            description="Path to input features CSV file (inside slidex-ml container)",
        ),
        "output_dir": Param(
            default="/app/inference_results",
            type="string",
            description="Output directory for prediction results (inside slidex-ml container)",
        ),
        "model_version": Param(
            default="",
            type="string",
            description="Specific model version (leave empty for latest)",
        ),
    },
) as dag:

    inference = BashOperator(
        task_id="inference",
        bash_command=(
            'docker exec slidex-ml slidex-ml inference-from-csv '
            '{{ params.features_csv }} {{ params.isa }} '
            '--targets {{ params.targets }} '
            '--output-dir {{ params.output_dir }}'
            '{% if params.model_version %} --model-version {{ params.model_version }}{% endif %}'
        ),
        doc="Run batch inference from pre-extracted features CSV using trained models",
        execution_timeout=timedelta(hours=1),
    )
