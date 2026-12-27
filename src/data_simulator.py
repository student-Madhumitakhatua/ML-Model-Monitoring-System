"""Simulate incoming production batches with and without data drift."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from src.config import CURRENT_DIR, RANDOM_STATE, TARGET_COLUMN
from src.data_loader import get_feature_columns

# Key clinical measurements prone to hospital/scanner calibration shifts
MODERATE_DRIFT_FEATURES = [
    "mean_radius",
    "mean_texture",
    "mean_perimeter",
    "mean_area",
    "mean_compactness",
    "mean_concavity",
    "mean_concave_points",
    "radius_error",
    "perimeter_error",
    "area_error",
    "worst_radius",
    "worst_texture",
    "worst_perimeter",
    "worst_area",
    "worst_concavity",
    "worst_concave_points",
]


def simulate_batches(
    reference_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    overwrite: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Generate three simulated production batches from the unseen holdout pool.

    1. batch_1_no_drift.csv: Unmodified holdout samples (same distribution as training).
    2. batch_2_drift.csv: Moderate-to-high covariate shift simulating scanner calibration
       drift across key morphological features, causing real accuracy degradation.
    3. batch_3_severe_drift.csv: Severe domain shift + elevated sensor noise simulating
       major upstream pipeline corruption or uncalibrated equipment.
    """
    CURRENT_DIR.mkdir(parents=True, exist_ok=True)
    feature_cols = get_feature_columns(reference_df)
    ref_stats = reference_df[feature_cols].agg(["mean", "std"])

    rng = np.random.default_rng(RANDOM_STATE)
    paths = {
        "batch_1_no_drift": CURRENT_DIR / "batch_1_no_drift.csv",
        "batch_2_drift": CURRENT_DIR / "batch_2_drift.csv",
        "batch_3_severe_drift": CURRENT_DIR / "batch_3_severe_drift.csv",
    }

    if not overwrite and all(p.exists() for p in paths.values()):
        return {name: pd.read_csv(path) for name, path in paths.items()}

    # 1. No-drift batch: strictly unseen i.i.d. holdout samples
    batch_1 = holdout_df.copy().reset_index(drop=True)
    batch_1.to_csv(paths["batch_1_no_drift"], index=False)

    # 2. Moderate-to-high drift batch: calibration offset + slight scale + sensor noise
    # Chosen so ~40-53% of features drift and accuracy visibly drops below 0.90 SLA
    batch_2 = holdout_df.copy().reset_index(drop=True)
    for idx, col in enumerate(MODERATE_DRIFT_FEATURES):
        if col not in batch_2.columns:
            continue
        mu = float(ref_stats.loc["mean", col])
        sigma = float(ref_stats.loc["std", col])
        if sigma == 0:
            continue
        # Shift mostly upward (like an uncalibrated imaging threshold inflating sizes/scores)
        direction = 1.0 if idx % 6 != 0 else -1.0
        shift = direction * rng.uniform(0.65, 1.15) * sigma
        scale = rng.uniform(1.05, 1.25)
        noise = rng.normal(loc=0.0, scale=0.35 * sigma, size=len(batch_2))
        shifted = (batch_2[col] - mu) * scale + mu + shift + noise
        # Keep strictly non-negative physical measurements >= 0
        batch_2[col] = np.clip(shifted, a_min=0.0, a_max=None)

    batch_2.to_csv(paths["batch_2_drift"], index=False)

    # 3. Severe drift batch: major distribution shift + heavy sensor noise across all features
    batch_3 = holdout_df.copy().reset_index(drop=True)
    for idx, col in enumerate(feature_cols):
        mu = float(ref_stats.loc["mean", col])
        sigma = float(ref_stats.loc["std", col])
        if sigma == 0:
            continue
        if col in MODERATE_DRIFT_FEATURES:
            direction = 1.0 if idx % 5 != 0 else -1.0
            shift = direction * rng.uniform(1.35, 2.25) * sigma
            scale = rng.uniform(1.20, 1.55)
            noise = rng.normal(loc=0.0, scale=1.15 * sigma, size=len(batch_3))
        else:
            shift = rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.05) * sigma
            scale = rng.uniform(1.05, 1.25)
            noise = rng.normal(loc=0.0, scale=0.80 * sigma, size=len(batch_3))
        shifted = (batch_3[col] - mu) * scale + mu + shift + noise
        batch_3[col] = np.clip(shifted, a_min=0.0, a_max=None)

    batch_3.to_csv(paths["batch_3_severe_drift"], index=False)

    return {
        "batch_1_no_drift": batch_1,
        "batch_2_drift": batch_2,
        "batch_3_severe_drift": batch_3,
    }


def get_batch_metadata_summary(batches: Dict[str, pd.DataFrame]) -> list[dict]:
    """Return quick descriptive stats for each simulated batch."""
    summary = []
    for name, df in batches.items():
        summary.append(
            {
                "batch_id": name,
                "n_samples": len(df),
                "positive_rate": float(df[TARGET_COLUMN].mean()) if TARGET_COLUMN in df else None,
            }
        )
    return summary
