"""Statistical data drift detection using PSI, Kolmogorov-Smirnov test, and Wasserstein distance."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

from src.config import (
    DATASET_DRIFT_SHARE_THRESHOLD,
    DATASET_WARN_SHARE_THRESHOLD,
    DRIFT_REPORT_PATH,
    KS_ALPHA,
    PSI_BINS,
    PSI_DRIFT_THRESHOLD,
    PSI_EPSILON,
    PSI_WARNING_THRESHOLD,
    REPORTS_DIR,
)
from src.data_loader import get_feature_columns


def calculate_psi(
    reference: np.ndarray | pd.Series,
    current: np.ndarray | pd.Series,
    n_bins: int = PSI_BINS,
    epsilon: float = PSI_EPSILON,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays.

    Uses quantile bin edges fitted on the reference distribution with (-inf, +inf)
    outer bounds so out-of-range drifted observations are captured in tail bins.

    Interpretation:
        PSI < 0.10        : No significant shift
        0.10 <= PSI < 0.20: Moderate shift (monitor/warning)
        PSI >= 0.20       : Significant drift (action required)
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]

    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    # Constant feature check
    if np.all(ref == ref[0]) and np.all(cur == ref[0]):
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(ref, quantiles)
    # Remove duplicate edges (e.g., heavily tied distributions) and expand tails to infinity
    interior_edges = np.unique(edges[1:-1])
    if len(interior_edges) == 0:
        # Fall back to equal-width edges around reference range
        if ref.min() == ref.max():
            interior_edges = np.array([ref[0]])
        else:
            interior_edges = np.linspace(ref.min(), ref.max(), n_bins + 1)[1:-1]

    bin_edges = np.concatenate(([-np.inf], interior_edges, [np.inf]))

    ref_counts, _ = np.histogram(ref, bins=bin_edges)
    cur_counts, _ = np.histogram(cur, bins=bin_edges)

    ref_pct = ref_counts / max(ref_counts.sum(), 1)
    cur_pct = cur_counts / max(cur_counts.sum(), 1)

    # Smooth zero bins and renormalize so distributions strictly sum to 1
    ref_pct = np.where(ref_pct == 0, epsilon, ref_pct)
    cur_pct = np.where(cur_pct == 0, epsilon, cur_pct)
    ref_pct = ref_pct / ref_pct.sum()
    cur_pct = cur_pct / cur_pct.sum()

    psi_value = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(psi_value, 0.0)


def classify_psi(psi_value: float) -> str:
    """Map a PSI value to a human-readable drift status."""
    if psi_value >= PSI_DRIFT_THRESHOLD:
        return "Significant Drift"
    if psi_value >= PSI_WARNING_THRESHOLD:
        return "Moderate Drift"
    return "No Drift"


def detect_feature_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    batch_id: str,
    scenario: str = "",
    timestamp: str = "",
    psi_threshold: float = PSI_DRIFT_THRESHOLD,
    psi_warn_threshold: float = PSI_WARNING_THRESHOLD,
    ks_alpha: float = KS_ALPHA,
) -> Tuple[pd.DataFrame, dict]:
    """Run PSI, two-sample KS test, and Wasserstein distance across all features."""
    feature_cols = get_feature_columns(reference_df)
    rows: List[dict] = []

    for feature in feature_cols:
        ref_vals = reference_df[feature].dropna().to_numpy(dtype=float)
        cur_vals = current_df[feature].dropna().to_numpy(dtype=float)

        psi_value = calculate_psi(ref_vals, cur_vals)
        ks_stat, ks_p_value = ks_2samp(ref_vals, cur_vals)

        ref_mean = float(np.mean(ref_vals))
        ref_std = float(np.std(ref_vals, ddof=1)) if len(ref_vals) > 1 else 0.0
        cur_mean = float(np.mean(cur_vals))
        cur_std = float(np.std(cur_vals, ddof=1)) if len(cur_vals) > 1 else 0.0

        mean_shift_z = (cur_mean - ref_mean) / ref_std if ref_std > 0 else 0.0
        norm_wasserstein = (
            float(wasserstein_distance(ref_vals, cur_vals)) / ref_std if ref_std > 0 else 0.0
        )

        psi_drift = bool(psi_value >= psi_threshold)
        psi_warning = bool(psi_warn_threshold <= psi_value < psi_threshold)
        ks_drift = bool(ks_p_value < ks_alpha)

        # Conservative feature drift flag: significant PSI OR statistically significant KS
        # with at least a noticeable effect (PSI >= warning threshold)
        drift_detected = bool(psi_drift or (ks_drift and psi_value >= psi_warn_threshold))

        rows.append(
            {
                "batch_id": batch_id,
                "timestamp": timestamp,
                "scenario": scenario,
                "feature": feature,
                "psi": round(psi_value, 6),
                "psi_status": classify_psi(psi_value),
                "ks_statistic": round(float(ks_stat), 6),
                "ks_p_value": float(ks_p_value),
                "ks_drift": ks_drift,
                "psi_drift": psi_drift,
                "psi_warning": psi_warning,
                "wasserstein_norm": round(norm_wasserstein, 6),
                "ref_mean": round(ref_mean, 6),
                "ref_std": round(ref_std, 6),
                "cur_mean": round(cur_mean, 6),
                "cur_std": round(cur_std, 6),
                "mean_shift_z": round(float(mean_shift_z), 4),
                "drift_detected": drift_detected,
            }
        )

    batch_report_df = pd.DataFrame(rows)
    n_features = len(batch_report_df)
    n_drifted = int(batch_report_df["drift_detected"].sum())
    n_psi_sig = int(batch_report_df["psi_drift"].sum())
    n_ks_sig = int(batch_report_df["ks_drift"].sum())
    drift_share = n_drifted / n_features if n_features else 0.0

    dataset_drift_detected = bool(drift_share >= DATASET_DRIFT_SHARE_THRESHOLD)
    if dataset_drift_detected:
        batch_status = "CRITICAL" if drift_share >= 0.50 else "DRIFT DETECTED"
    elif drift_share >= DATASET_WARN_SHARE_THRESHOLD or n_psi_sig >= 1:
        batch_status = "WARNING"
    else:
        batch_status = "NO DRIFT"

    top_features = (
        batch_report_df.sort_values("psi", ascending=False)["feature"].head(5).tolist()
    )

    summary = {
        "batch_id": batch_id,
        "timestamp": timestamp,
        "scenario": scenario,
        "n_samples": int(len(current_df)),
        "n_features": n_features,
        "n_drifted_features": n_drifted,
        "n_psi_significant": n_psi_sig,
        "n_ks_significant": n_ks_sig,
        "drift_share": round(drift_share, 4),
        "mean_psi": round(float(batch_report_df["psi"].mean()), 4),
        "max_psi": round(float(batch_report_df["psi"].max()), 4),
        "mean_ks_stat": round(float(batch_report_df["ks_statistic"].mean()), 4),
        "dataset_drift_detected": dataset_drift_detected,
        "status": batch_status,
        "top_drifted_features": top_features,
    }

    return batch_report_df, summary


def run_drift_detection(
    reference_df: pd.DataFrame,
    batches: Dict[str, pd.DataFrame],
    batch_meta: Dict[str, dict],
    save_path=DRIFT_REPORT_PATH,
) -> Tuple[pd.DataFrame, List[dict]]:
    """Run drift detection across all production batches and save CSV report."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    all_frames: List[pd.DataFrame] = []
    summaries: List[dict] = []

    for batch_id, batch_df in batches.items():
        meta = batch_meta.get(batch_id, {})
        df_res, summary = detect_feature_drift(
            reference_df=reference_df,
            current_df=batch_df,
            batch_id=batch_id,
            scenario=meta.get("scenario", ""),
            timestamp=meta.get("timestamp", ""),
        )
        all_frames.append(df_res)
        summaries.append(summary)

    combined_df = pd.concat(all_frames, ignore_index=True)
    if save_path is not None:
        combined_df.to_csv(save_path, index=False)

    return combined_df, summaries
