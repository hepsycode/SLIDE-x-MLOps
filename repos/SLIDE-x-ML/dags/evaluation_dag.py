"""SLIDE-x-ML Model Evaluation DAG.

Evaluates single-target models across all valid targets per ISA:
1. Loading test data
2. Iterating over all valid targets for the ISA
3. Evaluating each single-target production model
4. Checking for performance regression per target
5. Generating evaluation reports
6. Ground truth evaluation
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator

default_args = {
    "owner": "slidex-ml",
    "depends_on_past": False,
    "email_on_failure": True,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


def load_test_data(**context):
    """Load test data for evaluation."""
    from services.ingestion import DataLoader
    from config.settings import ISAType

    isa = context["params"].get("isa")
    version = context["params"].get("version", "latest")

    loader = DataLoader()

    # Find test splits
    datasets = loader.list_datasets(isa=ISAType(isa) if isa else None)
    test_data = [d for d in datasets if "_test.parquet" in d["object_path"]]

    if version != "latest":
        test_data = [d for d in test_data if d.get("version") == version]

    context["ti"].xcom_push(key="test_datasets", value=test_data)
    return len(test_data)


def evaluate_all_targets(**context):
    """Evaluate production models for all valid targets of each ISA."""
    from services.ingestion import DataLoader
    from services.evaluation import ModelEvaluator
    from services.validation import DataCleaner
    from config.settings import (
        ISAType,
        TargetType,
        get_targets_for_isa,
        validate_target_for_isa,
    )

    test_data = context["ti"].xcom_pull(key="test_datasets", task_ids="load_test")
    target_param = context["params"].get("target")  # Optional single target

    loader = DataLoader()
    evaluator = ModelEvaluator()
    cleaner = DataCleaner()

    eval_results = []
    for td in test_data:
        isa_name = td.get("isa")
        if not isa_name:
            continue

        isa_type = ISAType(isa_name)

        # Determine targets to evaluate
        if target_param:
            targets = [TargetType(target_param)]
        else:
            targets = get_targets_for_isa(isa_type)

        # Load test data once per ISA
        df_test = loader.load_parquet(td["object_path"])

        # Evaluate each target independently
        for target_type in targets:
            if not validate_target_for_isa(isa_type, target_type):
                continue

            if target_type.value not in df_test.columns:
                continue

            try:
                X_test, y_test = cleaner.split_features_target(
                    df_test, target_type, isa_type
                )

                result = evaluator.evaluate_from_registry(
                    isa=isa_type,
                    target=target_type,
                    X_test=X_test,
                    y_test=y_test,
                )
                result_dict = result.to_dict()
                result_dict["target"] = target_type.value
                eval_results.append(result_dict)
            except Exception as e:
                eval_results.append({
                    "isa": isa_name,
                    "target": target_type.value,
                    "error": str(e),
                })

    context["ti"].xcom_push(key="eval_results", value=eval_results)
    return len(eval_results)


def check_regression(**context):
    """Check for performance regression per ISA/target."""
    eval_results = context["ti"].xcom_pull(key="eval_results", task_ids="evaluate")
    threshold = context["params"].get("regression_threshold", 10.0)

    regressions = []
    for result in eval_results:
        if result.get("error"):
            continue

        metrics = result.get("metrics", {})
        mae = metrics.get("mae", 0)

        # Placeholder: in production, compare against stored baseline
        baseline_mae = context["params"].get("baseline_mae", mae * 0.9)

        if baseline_mae > 0:
            pct_change = (mae - baseline_mae) / baseline_mae * 100
            if pct_change > threshold:
                regressions.append({
                    "isa": result.get("isa"),
                    "target": result.get("target"),
                    "model_name": f"slidex-{result.get('isa')}-{result.get('target')}",
                    "current_mae": mae,
                    "baseline_mae": baseline_mae,
                    "pct_change": pct_change,
                })

    context["ti"].xcom_push(key="regressions", value=regressions)

    if regressions:
        return "alert_regression"
    return "generate_report"


def alert_regression(**context):
    """Send alert for performance regression."""
    regressions = context["ti"].xcom_pull(key="regressions", task_ids="check_regression")

    for reg in regressions:
        print(
            f"REGRESSION ALERT: {reg['model_name']} - "
            f"MAE increased by {reg['pct_change']:.1f}%"
        )

    return len(regressions)


def generate_report(**context):
    """Generate evaluation report."""
    eval_results = context["ti"].xcom_pull(key="eval_results", task_ids="evaluate")

    report = {
        "generated_at": datetime.utcnow().isoformat(),
        "num_evaluations": len(eval_results),
        "results_by_target": {},
    }

    for r in eval_results:
        target = r.get("target", "unknown")
        if target not in report["results_by_target"]:
            report["results_by_target"][target] = []
        report["results_by_target"][target].append(r)

    context["ti"].xcom_push(key="report", value=report)
    return report


def evaluate_ground_truth(**context):
    """Evaluate against ground truth data for all targets."""
    from services.ingestion import DataLoader
    from services.evaluation import ModelEvaluator
    from services.validation import DataCleaner
    from config.settings import (
        ISAType,
        TargetType,
        get_targets_for_isa,
        validate_target_for_isa,
    )

    isa = context["params"].get("isa")
    target_param = context["params"].get("target")

    if not isa:
        return "No ISA specified for ground truth evaluation"

    loader = DataLoader()
    evaluator = ModelEvaluator()
    cleaner = DataCleaner()

    isa_type = ISAType(isa)

    # Determine targets
    if target_param:
        targets = [TargetType(target_param)]
    else:
        targets = get_targets_for_isa(isa_type)

    # Find ground truth data
    datasets = loader.list_datasets(isa=isa_type)
    gt_data = [d for d in datasets if "ground_truth" in d["object_path"]]

    if not gt_data:
        return "No ground truth data found"

    df_gt = loader.load_parquet(gt_data[0]["object_path"])

    gt_results = []
    for target_type in targets:
        if not validate_target_for_isa(isa_type, target_type):
            continue
        if target_type.value not in df_gt.columns:
            continue

        try:
            X_gt, y_gt = cleaner.split_features_target(df_gt, target_type, isa_type)

            result = evaluator.evaluate_ground_truth(
                isa=isa_type,
                target=target_type,
                gt_features=X_gt,
                gt_targets=y_gt,
            )
            gt_results.append(result.to_dict())
        except Exception as e:
            gt_results.append({
                "isa": isa,
                "target": target_type.value,
                "error": str(e),
            })

    context["ti"].xcom_push(key="gt_results", value=gt_results)
    return gt_results


with DAG(
    dag_id="slidex_evaluation",
    default_args=default_args,
    description="SLIDE-x-ML single-target model evaluation pipeline",
    schedule_interval="@weekly",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["slidex", "evaluation", "monitoring", "single-target"],
    params={
        "isa": None,
        "version": "latest",
        "target": None,  # None = evaluate ALL targets for the ISA
        "regression_threshold": 10.0,
        "baseline_mae": None,
    },
) as dag:

    start = EmptyOperator(task_id="start")

    load_test = PythonOperator(
        task_id="load_test",
        python_callable=load_test_data,
        provide_context=True,
    )

    evaluate = PythonOperator(
        task_id="evaluate",
        python_callable=evaluate_all_targets,
        provide_context=True,
    )

    check = BranchPythonOperator(
        task_id="check_regression",
        python_callable=check_regression,
        provide_context=True,
    )

    alert = PythonOperator(
        task_id="alert_regression",
        python_callable=alert_regression,
        provide_context=True,
    )

    report = PythonOperator(
        task_id="generate_report",
        python_callable=generate_report,
        provide_context=True,
        trigger_rule="none_failed_min_one_success",
    )

    gt_eval = PythonOperator(
        task_id="ground_truth_eval",
        python_callable=evaluate_ground_truth,
        provide_context=True,
    )

    end = EmptyOperator(
        task_id="end",
        trigger_rule="none_failed_min_one_success",
    )

    start >> load_test >> evaluate >> check
    check >> alert >> report
    check >> report
    report >> gt_eval >> end
