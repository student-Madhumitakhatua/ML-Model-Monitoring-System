"""Model performance tracking and prediction drift monitoring across batches."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.config import (
    ACCURACY_DROP_THRESHOLD,
    ACCURACY_MIN_THRESHOLD,
    F1_MIN_THRESHOLD,
    PERFORMANCE_REPORT_PATH,
    PRED_DRIFT_WARNING_THRESHOLD,
    RECALL_MIN_THRESHOLD,
    REPORTS_DIR,
    TARGET_COLUMN,
)
from src.data_loader import get_feature_columns
from src.drift_detection import calculate_psi


def evaluate_batch_performance(
    model: Pipeline,
    reference_df: pd.DataFrame,
    batch_df: pd.DataFrame,
    batch_id: str,
    baseline_accuracy: float,
    scenario: str = "",
    timestamp: str = "",
) -> dict:
    """Evaluate classification metrics and prediction probability drift for a batch."""
    feature_cols = get_feature_columns(reference_df)

    X_ref = reference_df[feature_cols]
    ref_probs = model.predict_proba(X_ref)[:, 1]

    X_batch = batch_df[feature_cols]
    y_true = batch_df[TARGET_COLUMN].to_numpy()
    y_pred = model.predict(X_batch)
    y_prob = model.predict_proba(X_batch)[:, 1]

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else np.nan
    error_rate = 1.0 - acc
    accuracy_drop = baseline_accuracy - acc

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    pred_psi = calculate_psi(ref_probs, y_prob)

    reasons: List[str] = []
    if acc < ACCURACY_MIN_THRESHOLD:
        reasons.append(f"accuracy {acc:.3f} < {ACCURACY_MIN_THRESHOLD:.2f}")
    if accuracy_drop >= ACCURACY_DROP_THRESHOLD:
        reasons.append(f"accuracy drop {accuracy_drop:.3f} >= {ACCURACY_DROP_THRESHOLD:.2f}")
    if f1 < F1_MIN_THRESHOLD:
        reasons.append(f"f1 {f1:.3f} < {F1_MIN_THRESHOLD:.2f}")
    if rec < RECALL_MIN_THRESHOLD:
        reasons.append(f"recall {rec:.3f} < {RECALL_MIN_THRESHOLD:.2f}")

    performance_degraded = bool(reasons)
    if acc < ACCURACY_MIN_THRESHOLD or accuracy_drop >= ACCURACY_DROP_THRESHOLD:
        status = "DEGRADED"
    elif performance_degraded or pred_psi >= PRED_DRIFT_WARNING_THRESHOLD:
        status = "WARNING"
    else:
        status = "HEALTHY"

    return {
        "batch_id": batch_id,
        "timestamp": timestamp,
        "scenario": scenario,
        "n_samples": int(len(batch_df)),
        "accuracy": round(acc, 4),
        "error_rate": round(error_rate, 4),
        "accuracy_drop_vs_baseline": round(accuracy_drop, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4) if not np.isnan(roc_auc) else None,
        "prediction_positive_rate": round(float(np.mean(y_pred)), 4),
        "actual_positive_rate": round(float(np.mean(y_true)), 4),
        "mean_confidence": round(float(np.mean(np.maximum(y_prob, 1.0 - y_prob))), 4),
        "prediction_psi": round(pred_psi, 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "performance_degraded": performance_degraded,
        "status": status,
        "degradation_reasons": "; ".join(reasons) if reasons else "None",
    }


def run_performance_monitoring(
    model: Pipeline,
    reference_df: pd.DataFrame,
    batches: Dict[str, pd.DataFrame],
    batch_meta: Dict[str, dict],
    baseline_metrics: dict,
    save_path=PERFORMANCE_REPORT_PATH,
) -> pd.DataFrame:
    """Track baseline + batch performance metrics over time and save CSV report."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    baseline_acc = float(baseline_metrics["accuracy"])

    records: List[dict] = [
        {
            "batch_id": baseline_metrics["batch_id"],
            "timestamp": baseline_metrics["timestamp"],
            "scenario": baseline_metrics["scenario"],
            "n_samples": baseline_metrics["n_samples"],
            "accuracy": round(baseline_acc, 4),
            "error_rate": round(float(baseline_metrics["error_rate"]), 4),
            "accuracy_drop_vs_baseline": 0.0,
            "precision": round(float(baseline_metrics["precision"]), 4),
            "recall": round(float(baseline_metrics["recall"]), 4),
            "f1_score": round(float(baseline_metrics["f1_score"]), 4),
            "roc_auc": round(float(baseline_metrics["roc_auc"]), 4),
            "prediction_positive_rate": round(float(baseline_metrics["prediction_positive_rate"]), 4),
            "actual_positive_rate": round(float(baseline_metrics["actual_positive_rate"]), 4),
            "mean_confidence": round(float(baseline_metrics["mean_confidence"]), 4),
            "prediction_psi": 0.0,
            "tp": None,
            "fp": None,
            "tn": None,
            "fn": None,
            "performance_degraded": False,
            "status": "BASELINE",
            "degradation_reasons": "None",
        }
    ]

    for batch_id, batch_df in batches.items():
        meta = batch_meta.get(batch_id, {})
        metrics = evaluate_batch_performance(
            model=model,
            reference_df=reference_df,
            batch_df=batch_df,
            batch_id=batch_id,
            baseline_accuracy=baseline_acc,
            scenario=meta.get("scenario", ""),
            timestamp=meta.get("timestamp", ""),
        )
        records.append(metrics)

    perf_df = pd.DataFrame(records)
    if save_path is not None:
        perf_df.to_csv(save_path, index=False)

    return perf_df
