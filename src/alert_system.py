"""Threshold-based alerting system with structured logging and optional Slack webhook."""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import pandas as pd

from src.config import (
    ACCURACY_DROP_THRESHOLD,
    ACCURACY_MIN_THRESHOLD,
    ALERTS_REPORT_PATH,
    DATASET_DRIFT_SHARE_THRESHOLD,
    DATASET_WARN_SHARE_THRESHOLD,
    F1_MIN_THRESHOLD,
    LOG_FILE_PATH,
    LOGS_DIR,
    PRED_DRIFT_CRITICAL_THRESHOLD,
    PRED_DRIFT_WARNING_THRESHOLD,
    RECALL_MIN_THRESHOLD,
    REPORTS_DIR,
)


def setup_logger(log_path: Path = LOG_FILE_PATH, overwrite: bool = False) -> logging.Logger:
    """Configure a dedicated logger writing to both logs/monitoring.log and stdout."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("model_monitoring")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Clear existing handlers to avoid duplicate lines across repeated runs/tests
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    mode = "w" if overwrite else "a"
    file_handler = logging.FileHandler(log_path, mode=mode, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def send_slack_webhook(message: str, webhook_url: Optional[str] = None) -> bool:
    """Send an alert message to a Slack webhook if SLACK_WEBHOOK_URL is configured."""
    url = webhook_url or os.getenv("SLACK_WEBHOOK_URL")
    if not url:
        return False

    payload = json.dumps({"text": message}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def evaluate_alerts(
    drift_summaries: List[dict],
    performance_df: pd.DataFrame,
    validation_results: Optional[List[dict]] = None,
    log_path: Path = LOG_FILE_PATH,
    alerts_json_path: Optional[Path] = ALERTS_REPORT_PATH,
    overwrite_log: bool = True,
) -> List[dict]:
    """Evaluate validation, drift, and performance monitoring outputs and trigger alerts."""
    logger = setup_logger(log_path=log_path, overwrite=overwrite_log)
    alerts: List[dict] = []
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def emit(
        severity: str,
        batch_id: str,
        category: str,
        metric: str,
        value: float,
        threshold: float,
        message: str,
    ) -> None:
        alert = {
            "triggered_at": now_iso,
            "severity": severity,
            "batch_id": batch_id,
            "category": category,
            "metric": metric,
            "value": round(float(value), 4),
            "threshold": round(float(threshold), 4),
            "message": message,
        }
        alerts.append(alert)
        formatted = f"[{batch_id}] [{category}] {message}"
        if severity == "CRITICAL":
            logger.critical(formatted)
        elif severity == "WARNING":
            logger.warning(formatted)
        else:
            logger.info(formatted)

        if severity in {"WARNING", "CRITICAL"}:
            send_slack_webhook(f":rotating_light: *{severity}* {formatted}")

    logger.info("Starting ML model monitoring alert evaluation...")

    if validation_results:
        for val in validation_results:
            bid = val["batch_id"]
            if not val["passed"]:
                emit(
                    severity="CRITICAL",
                    batch_id=bid,
                    category="DATA_VALIDATION",
                    metric="validation_passed",
                    value=0.0,
                    threshold=1.0,
                    message=f"Data validation failed: {'; '.join(val['issues'])}",
                )
            elif val.get("warnings"):
                emit(
                    severity="WARNING",
                    batch_id=bid,
                    category="DATA_VALIDATION",
                    metric="validation_warnings",
                    value=float(len(val["warnings"])),
                    threshold=0.0,
                    message=f"Data validation warnings: {'; '.join(val['warnings'])}",
                )
            else:
                logger.info("[%s] [DATA_VALIDATION] Passed — schema, dtypes, nulls, and ranges valid.", bid)

    perf_by_batch = {
        row["batch_id"]: row
        for _, row in performance_df.iterrows()
        if row["batch_id"] != "baseline_cv"
    }

    for summary in drift_summaries:
        batch_id = summary["batch_id"]
        drift_share = float(summary["drift_share"])
        n_drifted = int(summary["n_drifted_features"])
        n_features = int(summary["n_features"])
        max_psi = float(summary["max_psi"])
        top_feats = ", ".join(summary["top_drifted_features"][:3])

        # 1. Data drift checks
        if drift_share >= DATASET_DRIFT_SHARE_THRESHOLD:
            severity = "CRITICAL" if drift_share >= 0.50 else "WARNING"
            emit(
                severity=severity,
                batch_id=batch_id,
                category="DATA_DRIFT",
                metric="drift_share",
                value=drift_share,
                threshold=DATASET_DRIFT_SHARE_THRESHOLD,
                message=(
                    f"Dataset drift detected: {n_drifted}/{n_features} features "
                    f"({drift_share:.1%}) drifted (threshold={DATASET_DRIFT_SHARE_THRESHOLD:.0%}, "
                    f"max_PSI={max_psi:.3f}). Top features: {top_feats}"
                ),
            )
        elif drift_share >= DATASET_WARN_SHARE_THRESHOLD:
            emit(
                severity="WARNING",
                batch_id=batch_id,
                category="DATA_DRIFT",
                metric="drift_share",
                value=drift_share,
                threshold=DATASET_WARN_SHARE_THRESHOLD,
                message=(
                    f"Elevated feature shift: {n_drifted}/{n_features} features "
                    f"({drift_share:.1%}) shifted (warn_threshold={DATASET_WARN_SHARE_THRESHOLD:.0%}, "
                    f"max_PSI={max_psi:.3f})."
                ),
            )
        else:
            logger.info(
                "[%s] [DATA_DRIFT] Healthy — %d/%d features (%.1f%%) drifted (max_PSI=%.3f).",
                batch_id,
                n_drifted,
                n_features,
                drift_share * 100.0,
                max_psi,
            )

        # 2. Performance & prediction drift checks
        perf = perf_by_batch.get(batch_id)
        if perf is None:
            continue

        acc = float(perf["accuracy"])
        acc_drop = float(perf["accuracy_drop_vs_baseline"])
        f1 = float(perf["f1_score"])
        recall = float(perf["recall"])
        pred_psi = float(perf["prediction_psi"])

        if acc < ACCURACY_MIN_THRESHOLD:
            emit(
                severity="CRITICAL",
                batch_id=batch_id,
                category="PERFORMANCE",
                metric="accuracy",
                value=acc,
                threshold=ACCURACY_MIN_THRESHOLD,
                message=(
                    f"Accuracy degradation detected: accuracy={acc:.4f} fell below "
                    f"threshold={ACCURACY_MIN_THRESHOLD:.2f} (drop={acc_drop:.4f} vs baseline)."
                ),
            )
        elif acc_drop >= ACCURACY_DROP_THRESHOLD:
            emit(
                severity="WARNING",
                batch_id=batch_id,
                category="PERFORMANCE",
                metric="accuracy_drop",
                value=acc_drop,
                threshold=ACCURACY_DROP_THRESHOLD,
                message=(
                    f"Accuracy dropped by {acc_drop:.4f} vs baseline "
                    f"(threshold={ACCURACY_DROP_THRESHOLD:.2f})."
                ),
            )
        else:
            logger.info(
                "[%s] [PERFORMANCE] Healthy — accuracy=%.4f, f1=%.4f, recall=%.4f.",
                batch_id,
                acc,
                f1,
                recall,
            )

        if f1 < F1_MIN_THRESHOLD:
            emit(
                severity="CRITICAL",
                batch_id=batch_id,
                category="PERFORMANCE",
                metric="f1_score",
                value=f1,
                threshold=F1_MIN_THRESHOLD,
                message=f"F1 score degraded: f1={f1:.4f} < threshold={F1_MIN_THRESHOLD:.2f}.",
            )

        if recall < RECALL_MIN_THRESHOLD:
            emit(
                severity="CRITICAL",
                batch_id=batch_id,
                category="PERFORMANCE",
                metric="recall",
                value=recall,
                threshold=RECALL_MIN_THRESHOLD,
                message=(
                    f"Recall degraded (missed malignant/positive checks risk): "
                    f"recall={recall:.4f} < threshold={RECALL_MIN_THRESHOLD:.2f}."
                ),
            )

        if pred_psi >= PRED_DRIFT_CRITICAL_THRESHOLD:
            emit(
                severity="CRITICAL",
                batch_id=batch_id,
                category="PREDICTION_DRIFT",
                metric="prediction_psi",
                value=pred_psi,
                threshold=PRED_DRIFT_CRITICAL_THRESHOLD,
                message=(
                    f"Prediction distribution drift detected: pred_PSI={pred_psi:.4f} >= "
                    f"{PRED_DRIFT_CRITICAL_THRESHOLD:.2f}."
                ),
            )
        elif pred_psi >= PRED_DRIFT_WARNING_THRESHOLD:
            emit(
                severity="WARNING",
                batch_id=batch_id,
                category="PREDICTION_DRIFT",
                metric="prediction_psi",
                value=pred_psi,
                threshold=PRED_DRIFT_WARNING_THRESHOLD,
                message=(
                    f"Moderate prediction shift: pred_PSI={pred_psi:.4f} >= "
                    f"{PRED_DRIFT_WARNING_THRESHOLD:.2f}."
                ),
            )

    logger.info("Monitoring complete. Total alerts triggered: %d", len(alerts))

    # Close file handlers promptly (avoids open-handle locks on Windows)
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)

    if alerts_json_path is not None:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        alerts_json_path.write_text(json.dumps(alerts, indent=2), encoding="utf-8")

    return alerts
