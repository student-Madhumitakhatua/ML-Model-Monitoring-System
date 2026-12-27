"""Input data validation checks run before drift detection and model inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import MAX_MISSING_RATIO, REPORTS_DIR, TARGET_COLUMN, VALIDATION_REPORT_PATH
from src.data_loader import get_feature_columns


def validate_batch(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    batch_id: str,
    max_missing_ratio: float = MAX_MISSING_RATIO,
) -> dict:
    """Validate an incoming batch against the reference dataset schema and quality rules.

    Checks performed:
      - Non-empty batch check
      - Schema check (missing/unexpected feature columns)
      - Numeric dtype check for all feature columns
      - Missing/NaN value ratio check
      - Infinite value check
      - Non-negativity sanity check for features that are non-negative in reference data
    """
    ref_features = get_feature_columns(reference_df)
    issues: List[str] = []
    warnings: List[str] = []

    if len(current_df) == 0:
        issues.append("Batch is empty (0 rows).")
        return {
            "batch_id": batch_id,
            "n_samples": 0,
            "passed": False,
            "status": "FAILED",
            "missing_columns": ref_features,
            "extra_columns": [],
            "non_numeric_columns": [],
            "high_missing_columns": [],
            "infinite_value_columns": [],
            "negative_value_columns": [],
            "has_target": TARGET_COLUMN in current_df.columns,
            "total_missing_cells": 0,
            "issues": issues,
            "warnings": warnings,
        }

    # Schema checks
    cur_features = get_feature_columns(current_df)
    missing_cols = [c for c in ref_features if c not in current_df.columns]
    extra_cols = [c for c in cur_features if c not in ref_features]
    if missing_cols:
        issues.append(f"Missing required feature columns: {missing_cols}")
    if extra_cols:
        warnings.append(f"Unexpected extra columns present: {extra_cols}")

    present_ref_cols = [c for c in ref_features if c in current_df.columns]

    non_numeric_cols: List[str] = []
    high_missing_cols: List[str] = []
    inf_cols: List[str] = []
    neg_cols: List[str] = []
    total_missing_cells = int(current_df[present_ref_cols].isna().sum().sum()) if present_ref_cols else 0

    for col in present_ref_cols:
        series = current_df[col]
        if not pd.api.types.is_numeric_dtype(series):
            non_numeric_cols.append(col)
            continue

        arr = series.to_numpy(dtype=float)
        missing_ratio = float(np.isnan(arr).mean())
        if missing_ratio > max_missing_ratio:
            high_missing_cols.append(f"{col} ({missing_ratio:.1%})")
        elif missing_ratio > 0:
            warnings.append(f"Column '{col}' has {missing_ratio:.1%} missing values.")

        if np.isinf(arr).any():
            inf_cols.append(col)

        ref_min = float(reference_df[col].min())
        if ref_min >= 0.0 and np.nanmin(arr) < 0.0:
            neg_cols.append(col)

    if non_numeric_cols:
        issues.append(f"Non-numeric feature columns: {non_numeric_cols}")
    if high_missing_cols:
        issues.append(f"Missing ratio > {max_missing_ratio:.0%}: {high_missing_cols}")
    if inf_cols:
        issues.append(f"Infinite values found in: {inf_cols}")
    if neg_cols:
        warnings.append(f"Negative values in non-negative reference features: {neg_cols}")

    passed = len(issues) == 0
    if not passed:
        status = "FAILED"
    elif warnings:
        status = "WARNING"
    else:
        status = "PASSED"

    return {
        "batch_id": batch_id,
        "n_samples": int(len(current_df)),
        "passed": passed,
        "status": status,
        "missing_columns": missing_cols,
        "extra_columns": extra_cols,
        "non_numeric_columns": non_numeric_cols,
        "high_missing_columns": high_missing_cols,
        "infinite_value_columns": inf_cols,
        "negative_value_columns": neg_cols,
        "has_target": TARGET_COLUMN in current_df.columns,
        "total_missing_cells": total_missing_cells,
        "issues": issues,
        "warnings": warnings,
    }


def run_data_validation(
    reference_df: pd.DataFrame,
    batches: Dict[str, pd.DataFrame],
    save_path: Path | None = VALIDATION_REPORT_PATH,
) -> Tuple[List[dict], bool]:
    """Validate all incoming batches against the reference dataset."""
    results = [
        validate_batch(reference_df=reference_df, current_df=batch_df, batch_id=batch_id)
        for batch_id, batch_df in batches.items()
    ]
    all_passed = all(r["passed"] for r in results)

    if save_path is not None:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results, all_passed
