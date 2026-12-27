"""Generate actionable retraining recommendations from validation, drift, and performance results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.config import REPORTS_DIR, RETRAINING_REPORT_PATH


def generate_retraining_recommendations(
    validation_results: List[dict],
    drift_summaries: List[dict],
    performance_df: pd.DataFrame,
    save_path: Path | None = RETRAINING_REPORT_PATH,
) -> List[dict]:
    """Produce a structured remediation/retraining decision per monitored batch."""
    val_by_batch: Dict[str, dict] = {v["batch_id"]: v for v in validation_results}
    perf_by_batch = {
        row["batch_id"]: row
        for _, row in performance_df.iterrows()
        if row["batch_id"] != "baseline_cv"
    }

    recommendations: List[dict] = []
    for summary in drift_summaries:
        bid = summary["batch_id"]
        val = val_by_batch.get(bid, {"passed": True, "status": "PASSED", "issues": []})
        perf = perf_by_batch.get(bid)

        val_passed = bool(val["passed"])
        drifted = bool(summary["dataset_drift_detected"])
        drift_share = float(summary["drift_share"])
        degraded = bool(perf["performance_degraded"]) if perf is not None else False
        acc = float(perf["accuracy"]) if perf is not None else None
        f1 = float(perf["f1_score"]) if perf is not None else None
        top_feats = summary.get("top_drifted_features", [])[:3]

        actions: List[str] = []
        if not val_passed:
            decision = "FIX_UPSTREAM_DATA"
            priority = "CRITICAL"
            retrain_required = False
            rationale = (
                f"Data validation failed ({'; '.join(val['issues'])}). "
                "Do not retrain on corrupted inputs until the upstream pipeline is fixed."
            )
            actions = [
                "Halt automated retraining on this batch.",
                "Audit upstream ETL/schema changes and fix missing/invalid feature fields.",
                "Re-run validation and drift detection once clean data arrives.",
            ]
        elif drifted and degraded:
            decision = "TRIGGER_RETRAINING_ML15"
            priority = "CRITICAL"
            retrain_required = True
            rationale = (
                f"Confirmed covariate drift ({drift_share:.1%} features drifted; top: {', '.join(top_feats)}) "
                f"co-occurs with performance degradation (accuracy={acc:.2%}, f1={f1:.2%})."
            )
            actions = [
                "Investigate root cause on top drifted features (calibration/sensor/domain shift).",
                "Flag low-confidence predictions for human-in-the-loop review immediately.",
                "Curate verified recent labeled data and trigger ML-15 retraining pipeline.",
                "Re-tune classification threshold, validate champion vs. challenger, and canary deploy.",
            ]
        elif degraded and not drifted:
            decision = "INVESTIGATE_CONCEPT_DRIFT"
            priority = "HIGH"
            retrain_required = True
            rationale = (
                f"Performance degraded (accuracy={acc:.2%}, f1={f1:.2%}) without major input feature drift. "
                "This suggests possible concept drift (change in P(Y|X)) or labeling issue."
            )
            actions = [
                "Audit recent ground-truth labels for labeling errors or class definition changes.",
                "Collect fresh labeled samples and trigger ML-15 retraining focused on recent data.",
            ]
        elif drifted and not degraded:
            decision = "MONITOR_AND_PREPARE_RETRAIN"
            priority = "MEDIUM"
            retrain_required = False
            rationale = (
                f"Input drift detected ({drift_share:.1%} features drifted), though accuracy ({acc:.2%}) "
                "remains above SLA. Schedule preventive evaluation."
            )
            actions = [
                "Track upcoming labeled batches closely for delayed performance drop.",
                "Prepare fresh labeled data slice for candidate ML-15 retraining if drift persists.",
            ]
        else:
            decision = "CONTINUE_MONITORING"
            priority = "LOW"
            retrain_required = False
            rationale = (
                f"Data validation passed, no meaningful drift ({drift_share:.1%} features drifted), "
                f"and performance is healthy (accuracy={acc:.2%}, f1={f1:.2%})."
            )
            actions = [
                "Continue serving the current production model.",
                "Keep scheduled batch monitoring active.",
            ]

        recommendations.append(
            {
                "batch_id": bid,
                "decision": decision,
                "priority": priority,
                "retrain_required": retrain_required,
                "validation_status": val["status"],
                "drift_detected": drifted,
                "performance_degraded": degraded,
                "rationale": rationale,
                "recommended_actions": actions,
            }
        )

    if save_path is not None:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(recommendations, indent=2), encoding="utf-8")

    return recommendations
