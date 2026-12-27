"""Dataset loading, stratified splitting, and model training utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    BASELINE_METRICS_PATH,
    HOLDOUT_DATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    REFERENCE_DATA_PATH,
    REFERENCE_DIR,
    REPORTS_DIR,
    TARGET_COLUMN,
)


def prepare_reference_and_model(
    force_retrain: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, Pipeline, dict]:
    """Load Breast Cancer dataset, split into reference and holdout pools, and train model.

    Uses a 60/40 stratified split:
      - 60% reference/training set (used to fit model and serve as drift reference distribution)
      - 40% holdout pool (strictly unseen data used to simulate production batches)

    Baseline performance is measured via 5-fold stratified out-of-fold CV on the
    reference set so it is free of in-sample overfitting.
    """
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if (
        not force_retrain
        and REFERENCE_DATA_PATH.exists()
        and HOLDOUT_DATA_PATH.exists()
        and MODEL_PATH.exists()
        and BASELINE_METRICS_PATH.exists()
    ):
        reference_df = pd.read_csv(REFERENCE_DATA_PATH)
        holdout_df = pd.read_csv(HOLDOUT_DATA_PATH)
        model = joblib.load(MODEL_PATH)
        baseline_metrics = json.loads(BASELINE_METRICS_PATH.read_text(encoding="utf-8"))
        return reference_df, holdout_df, model, baseline_metrics

    dataset = load_breast_cancer(as_frame=True)
    full_df = dataset.frame.copy()

    # Standardize column names to snake_case for cleaner reports/CSVs
    rename_map = {
        col: col.strip().lower().replace(" ", "_")
        for col in full_df.columns
        if col != TARGET_COLUMN
    }
    full_df = full_df.rename(columns=rename_map)

    reference_df, holdout_df = train_test_split(
        full_df,
        test_size=0.40,
        stratify=full_df[TARGET_COLUMN],
        random_state=RANDOM_STATE,
    )
    reference_df = reference_df.reset_index(drop=True)
    holdout_df = holdout_df.reset_index(drop=True)

    feature_cols = [c for c in reference_df.columns if c != TARGET_COLUMN]
    X_ref = reference_df[feature_cols]
    y_ref = reference_df[TARGET_COLUMN]

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    C=1.0,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    # Honest out-of-fold baseline metrics on the reference set
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_preds = cross_val_predict(model, X_ref, y_ref, cv=cv)
    oof_probs = cross_val_predict(model, X_ref, y_ref, cv=cv, method="predict_proba")[:, 1]

    baseline_metrics = {
        "batch_id": "baseline_cv",
        "timestamp": "2026-09-01",
        "scenario": "5-Fold CV Baseline (Reference)",
        "n_samples": int(len(reference_df)),
        "accuracy": float(accuracy_score(y_ref, oof_preds)),
        "error_rate": float(1.0 - accuracy_score(y_ref, oof_preds)),
        "precision": float(precision_score(y_ref, oof_preds, zero_division=0)),
        "recall": float(recall_score(y_ref, oof_preds, zero_division=0)),
        "f1_score": float(f1_score(y_ref, oof_preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_ref, oof_probs)),
        "prediction_positive_rate": float(np.mean(oof_preds)),
        "actual_positive_rate": float(np.mean(y_ref)),
        "mean_confidence": float(np.mean(np.maximum(oof_probs, 1.0 - oof_probs))),
    }

    # Fit final production model on full reference split
    model.fit(X_ref, y_ref)

    reference_df.to_csv(REFERENCE_DATA_PATH, index=False)
    holdout_df.to_csv(HOLDOUT_DATA_PATH, index=False)
    joblib.dump(model, MODEL_PATH)
    BASELINE_METRICS_PATH.write_text(json.dumps(baseline_metrics, indent=2), encoding="utf-8")

    return reference_df, holdout_df, model, baseline_metrics


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return numeric feature columns excluding target and metadata columns."""
    excluded = {TARGET_COLUMN, "batch_id", "timestamp", "scenario"}
    return [c for c in df.columns if c not in excluded]


def load_reference_data(path: Path = REFERENCE_DATA_PATH) -> pd.DataFrame:
    """Load the saved reference dataset."""
    return pd.read_csv(path)


def load_batch_data(path: Path) -> pd.DataFrame:
    """Load a simulated incoming production batch."""
    return pd.read_csv(path)


def load_model(path: Path = MODEL_PATH) -> Pipeline:
    """Load the persisted trained model artifact."""
    return joblib.load(path)
