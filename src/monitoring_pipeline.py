"""End-to-end orchestration pipeline for ML model monitoring and drift detection."""

from __future__ import annotations

import argparse
from typing import Dict

from src.alert_system import evaluate_alerts
from src.config import (
    ALERTS_REPORT_PATH,
    BATCH_FILES,
    DRIFT_REPORT_PATH,
    HTML_REPORT_PATH,
    LOG_FILE_PATH,
    PERFORMANCE_REPORT_PATH,
    RETRAINING_REPORT_PATH,
    VALIDATION_REPORT_PATH,
)
from src.data_loader import prepare_reference_and_model
from src.data_simulator import simulate_batches
from src.data_validator import run_data_validation
from src.drift_detection import run_drift_detection
from src.performance_monitor import run_performance_monitoring
from src.report_generator import generate_html_report
from src.retraining_advisor import generate_retraining_recommendations


def run_pipeline(
    force_retrain: bool = False,
    regenerate_data: bool = False,
    skip_report: bool = False,
) -> dict:
    """Execute the full monitoring workflow:

    Reference Data -> Current Data -> Data Validation -> Data Drift Detection ->
    Drift Alert -> Model Performance Check -> Accuracy/F1 Monitoring ->
    Performance Alert -> Dashboard & Reports -> Retraining Recommendation
    """
    # 1. Reference training data & trained model
    reference_df, holdout_df, model, baseline_metrics = prepare_reference_and_model(
        force_retrain=force_retrain
    )
    # 2. Current incoming production batches
    batches = simulate_batches(
        reference_df=reference_df,
        holdout_df=holdout_df,
        overwrite=regenerate_data,
    )

    batch_meta: Dict[str, dict] = {
        batch_id: {"scenario": scenario, "timestamp": ts, "path": str(path)}
        for batch_id, path, scenario, ts in BATCH_FILES
    }

    # 3. Data validation (schema, dtypes, missing values, infinities, ranges)
    validation_results, all_valid = run_data_validation(
        reference_df=reference_df,
        batches=batches,
        save_path=VALIDATION_REPORT_PATH,
    )

    # 4. Data drift detection (PSI, KS test, normalized Wasserstein)
    drift_df, drift_summaries = run_drift_detection(
        reference_df=reference_df,
        batches=batches,
        batch_meta=batch_meta,
        save_path=DRIFT_REPORT_PATH,
    )

    # 5. Model performance check & Accuracy / F1 / Recall monitoring
    performance_df = run_performance_monitoring(
        model=model,
        reference_df=reference_df,
        batches=batches,
        batch_meta=batch_meta,
        baseline_metrics=baseline_metrics,
        save_path=PERFORMANCE_REPORT_PATH,
    )

    # 6. Alerting (Validation + Drift + Performance + Prediction Drift alerts)
    alerts = evaluate_alerts(
        drift_summaries=drift_summaries,
        performance_df=performance_df,
        validation_results=validation_results,
        log_path=LOG_FILE_PATH,
        alerts_json_path=ALERTS_REPORT_PATH,
        overwrite_log=True,
    )

    # 7. Retraining recommendations
    recommendations = generate_retraining_recommendations(
        validation_results=validation_results,
        drift_summaries=drift_summaries,
        performance_df=performance_df,
        save_path=RETRAINING_REPORT_PATH,
    )

    # 8. Dashboard & HTML report generation
    html_path = None
    if not skip_report:
        html_path = generate_html_report(
            reference_df=reference_df,
            batches=batches,
            drift_df=drift_df,
            drift_summaries=drift_summaries,
            performance_df=performance_df,
            alerts=alerts,
            validation_results=validation_results,
            recommendations=recommendations,
            output_path=HTML_REPORT_PATH,
        )

    return {
        "baseline_metrics": baseline_metrics,
        "validation_results": validation_results,
        "all_valid": all_valid,
        "drift_df": drift_df,
        "drift_summaries": drift_summaries,
        "performance_df": performance_df,
        "alerts": alerts,
        "recommendations": recommendations,
        "html_report_path": str(html_path) if html_path else None,
    }


def print_summary(result: dict) -> None:
    """Print a clean terminal summary comparing all monitored batches."""
    print("\n" + "=" * 102)
    print("ML MODEL MONITORING SUMMARY")
    print("=" * 102)
    perf_df = result["performance_df"]
    perf_map = {r["batch_id"]: r for _, r in perf_df.iterrows()}
    val_map = {v["batch_id"]: v for v in result["validation_results"]}
    rec_map = {r["batch_id"]: r for r in result["recommendations"]}

    base = perf_map["baseline_cv"]
    print(
        f"Baseline (5-Fold CV on Reference): "
        f"Accuracy={base['accuracy']:.2%} | F1={base['f1_score']:.2%} | "
        f"Recall={base['recall']:.2%} | ROC-AUC={base['roc_auc']:.4f}"
    )
    print("-" * 102)
    header = (
        f"{'Batch ID':<22} {'Valid':>7} {'Drifted':>13} {'Accuracy':>9} "
        f"{'Verdict':>12} {'Recommendation':>26}"
    )
    print(header)
    print("-" * 102)
    for s in result["drift_summaries"]:
        bid = s["batch_id"]
        p = perf_map[bid]
        v = val_map[bid]
        rec = rec_map[bid]
        flagged = (not v["passed"]) or s["dataset_drift_detected"] or bool(p["performance_degraded"])
        verdict = "FLAGGED" if flagged else "NOT FLAGGED"
        drifted_str = f"{s['n_drifted_features']}/{s['n_features']} ({s['drift_share']:.0%})"
        print(
            f"{bid:<22} {v['status']:>7} {drifted_str:>13} "
            f"{p['accuracy']:>8.2%} {verdict:>12} {rec['decision']:>26}"
        )
    print("-" * 102)
    print(f"Alerts triggered : {len(result['alerts'])}")
    print(f"Validation JSON  : {VALIDATION_REPORT_PATH}")
    print(f"Drift CSV        : {DRIFT_REPORT_PATH}")
    print(f"Performance CSV  : {PERFORMANCE_REPORT_PATH}")
    print(f"Alerts JSON      : {ALERTS_REPORT_PATH}")
    print(f"Retraining JSON  : {RETRAINING_REPORT_PATH}")
    print(f"Log file         : {LOG_FILE_PATH}")
    if result["html_report_path"]:
        print(f"HTML report      : {result['html_report_path']}")
    print("=" * 102 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ML Model Monitoring and Drift Detection pipeline."
    )
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Re-split data and retrain the Breast Cancer classifier.",
    )
    parser.add_argument(
        "--regenerate-data",
        action="store_true",
        help="Regenerate simulated incoming production batches.",
    )
    parser.add_argument(
        "--skip-report",
        action="store_true",
        help="Skip generating the static HTML report.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    pipeline_result = run_pipeline(
        force_retrain=args.force_retrain,
        regenerate_data=args.regenerate_data,
        skip_report=args.skip_report,
    )
    print_summary(pipeline_result)
