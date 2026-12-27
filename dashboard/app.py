"""Interactive Streamlit dashboard for ML Model Monitoring and Drift Detection.

Run with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ACCURACY_MIN_THRESHOLD,
    ALERTS_REPORT_PATH,
    CURRENT_DIR,
    DATASET_DRIFT_SHARE_THRESHOLD,
    DRIFT_REPORT_PATH,
    PERFORMANCE_REPORT_PATH,
    PSI_DRIFT_THRESHOLD,
    PSI_WARNING_THRESHOLD,
    REFERENCE_DATA_PATH,
    RETRAINING_REPORT_PATH,
    VALIDATION_REPORT_PATH,
)
from src.monitoring_pipeline import run_pipeline

st.set_page_config(
    page_title="ML Model Monitoring Dashboard",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_artifacts():
    if not (
        DRIFT_REPORT_PATH.exists()
        and PERFORMANCE_REPORT_PATH.exists()
        and REFERENCE_DATA_PATH.exists()
        and VALIDATION_REPORT_PATH.exists()
        and RETRAINING_REPORT_PATH.exists()
    ):
        run_pipeline()
    drift_df = pd.read_csv(DRIFT_REPORT_PATH)
    perf_df = pd.read_csv(PERFORMANCE_REPORT_PATH)
    ref_df = pd.read_csv(REFERENCE_DATA_PATH)
    alerts = json.loads(ALERTS_REPORT_PATH.read_text(encoding="utf-8")) if ALERTS_REPORT_PATH.exists() else []
    validation = json.loads(VALIDATION_REPORT_PATH.read_text(encoding="utf-8")) if VALIDATION_REPORT_PATH.exists() else []
    recommendations = json.loads(RETRAINING_REPORT_PATH.read_text(encoding="utf-8")) if RETRAINING_REPORT_PATH.exists() else []
    return drift_df, perf_df, ref_df, alerts, validation, recommendations


drift_df, perf_df, ref_df, alerts, validation, recommendations = load_artifacts()

st.title("📊 ML Model Monitoring & Drift Detection")
st.caption("Breast Cancer Wisconsin Classifier — Statistical Data Drift (PSI & KS Test) and Performance Tracking")

# Sidebar controls
st.sidebar.header("Controls")
batch_ids = drift_df["batch_id"].unique().tolist()
selected_batch = st.sidebar.selectbox("Select Incoming Batch", batch_ids, index=min(1, len(batch_ids) - 1))
drifted_only = st.sidebar.checkbox("Show drifted features only", value=False)
if st.sidebar.button("Re-run Monitoring Pipeline"):
    st.cache_data.clear()
    run_pipeline()
    st.rerun()

batch_drift = drift_df[drift_df["batch_id"] == selected_batch].copy()
batch_perf = perf_df[perf_df["batch_id"] == selected_batch].iloc[0]
baseline_acc = float(perf_df.iloc[0]["accuracy"])
drift_share = float(batch_drift["drift_detected"].mean())
is_drifted = drift_share >= DATASET_DRIFT_SHARE_THRESHOLD

# Top KPI row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Selected Batch", selected_batch)
k2.metric(
    "Drifted Features",
    f"{int(batch_drift['drift_detected'].sum())}/{len(batch_drift)}",
    delta=f"{drift_share:.1%} share",
    delta_color="inverse" if is_drifted else "normal",
)
k3.metric("Max PSI", f"{batch_drift['psi'].max():.3f}", delta=f"mean {batch_drift['psi'].mean():.3f}")
k4.metric(
    "Accuracy",
    f"{batch_perf['accuracy']:.2%}",
    delta=f"{batch_perf['accuracy'] - baseline_acc:+.2%} vs CV baseline",
)
k5.metric("Total Alerts", len(alerts), delta=f"{sum(1 for a in alerts if a['severity'] == 'CRITICAL')} critical", delta_color="inverse")

if is_drifted or bool(batch_perf["performance_degraded"]):
    st.error(
        f"🚨 **FLAGGED**: `{selected_batch}` exceeded monitoring thresholds "
        f"(Drift share: {drift_share:.1%}, Accuracy: {batch_perf['accuracy']:.2%})."
    )
else:
    st.success(
        f"✅ **HEALTHY**: `{selected_batch}` is within all statistical drift and performance thresholds "
        f"(Drift share: {drift_share:.1%}, Accuracy: {batch_perf['accuracy']:.2%})."
    )

tab_overview, tab_validation, tab_features, tab_alerts, tab_remediation = st.tabs(
    ["📈 Trends Overview", "✅ Data Validation", "🔍 Feature Explorer", "🚨 Alerts", "🛠️ Retraining & Playbook"]
)

with tab_overview:
    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Performance Metrics Over Batches")
        fig, ax = plt.subplots(figsize=(7, 4))
        x = np.arange(len(perf_df))
        ax.plot(x, perf_df["accuracy"], marker="o", label="Accuracy", linewidth=2.2)
        ax.plot(x, perf_df["f1_score"], marker="s", label="F1 Score", linewidth=1.8)
        ax.plot(x, perf_df["recall"], marker="^", label="Recall", linewidth=1.8)
        ax.axhline(ACCURACY_MIN_THRESHOLD, color="red", linestyle="--", label=f"Min Accuracy ({ACCURACY_MIN_THRESHOLD:.2f})")
        ax.set_xticks(x)
        ax.set_xticklabels(perf_df["batch_id"], rotation=15, fontsize=8.5)
        ax.set_ylim(0, 1.08)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)

    with col_r:
        st.subheader("Data Drift Share by Batch")
        summary_df = drift_df.groupby("batch_id", sort=False).agg(
            drift_share=("drift_detected", "mean"),
            mean_psi=("psi", "mean"),
            max_psi=("psi", "max"),
        ).reset_index()
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        colors = ["#EF4444" if s >= DATASET_DRIFT_SHARE_THRESHOLD else "#10B981" for s in summary_df["drift_share"]]
        ax2.bar(summary_df["batch_id"], summary_df["drift_share"] * 100.0, color=colors, width=0.5)
        ax2.axhline(DATASET_DRIFT_SHARE_THRESHOLD * 100.0, color="red", linestyle="--", label="Threshold (30%)")
        ax2.set_ylabel("Drifted Features (%)")
        ax2.set_ylim(0, 108)
        ax2.grid(True, axis="y", linestyle="--", alpha=0.5)
        ax2.legend(fontsize=8)
        fig2.tight_layout()
        st.pyplot(fig2)

    st.subheader("Performance Report Table")
    st.dataframe(perf_df, use_container_width=True, hide_index=True)

with tab_features:
    feature_list = batch_drift.sort_values("psi", ascending=False)["feature"].tolist()
    selected_feature = st.selectbox("Inspect Feature Distribution", feature_list)

    batch_csv = CURRENT_DIR / f"{selected_batch}.csv"
    if batch_csv.exists():
        cur_df = pd.read_csv(batch_csv)
        feat_row = batch_drift[batch_drift["feature"] == selected_feature].iloc[0]
        fig3, ax3 = plt.subplots(figsize=(9.5, 3.8))
        ax3.hist(ref_df[selected_feature], bins=24, density=True, alpha=0.45, color="#2563EB", label="Reference (Train)")
        ax3.hist(cur_df[selected_feature], bins=24, density=True, histtype="step", linewidth=2.2, color="#EF4444" if feat_row["drift_detected"] else "#10B981", label=selected_batch)
        ax3.set_title(
            f"{selected_feature} | PSI={feat_row['psi']:.4f} ({feat_row['psi_status']}) | "
            f"KS={feat_row['ks_statistic']:.4f} (p={feat_row['ks_p_value']:.2e})"
        )
        ax3.set_ylabel("Density")
        ax3.legend()
        ax3.grid(True, linestyle="--", alpha=0.4)
        fig3.tight_layout()
        st.pyplot(fig3)

    display_df = batch_drift.sort_values("psi", ascending=False)
    if drifted_only:
        display_df = display_df[display_df["drift_detected"]]
    st.dataframe(display_df, use_container_width=True, hide_index=True)

with tab_alerts:
    st.subheader("Triggered Alert History")
    if alerts:
        st.dataframe(pd.DataFrame(alerts), use_container_width=True, hide_index=True)
    else:
        st.info("No alerts triggered.")

with tab_validation:
    st.subheader("Data Validation Results")
    if validation:
        val_display = pd.DataFrame(
            [
                {
                    "batch_id": v["batch_id"],
                    "status": v["status"],
                    "n_samples": v["n_samples"],
                    "total_missing_cells": v["total_missing_cells"],
                    "missing_columns": len(v["missing_columns"]),
                    "infinite_value_columns": len(v["infinite_value_columns"]),
                    "issues": "; ".join(v["issues"]) or "None",
                    "warnings": "; ".join(v["warnings"]) or "None",
                }
                for v in validation
            ]
        )
        st.dataframe(val_display, use_container_width=True, hide_index=True)
    else:
        st.info("No validation report found.")

with tab_remediation:
    st.subheader("Retraining Recommendations")
    for rec in recommendations:
        msg = f"**{rec['batch_id']}** → `{rec['decision']}` ({rec['priority']}): {rec['rationale']}"
        if rec["retrain_required"]:
            st.error(msg)
        elif rec["priority"] in {"HIGH", "MEDIUM"}:
            st.warning(msg)
        else:
            st.success(msg)
    st.divider()
    st.subheader("Production Remediation Workflow")
    st.markdown(
        """
        1. **Triage & Root Cause Analysis**: Inspect top drifted features (PSI/KS), check upstream ETL jobs, schema changes, or calibration logs.
        2. **Immediate Risk Mitigation**: Flag low-confidence predictions for human review or fall back to the previous validated model version.
        3. **Data Collection & Labeling**: Gather verified recent ground-truth labels and verify label distribution shift (concept drift vs covariate drift).
        4. **Automated Retraining (ML-15 Pipeline)**: Trigger retraining with merged historical + fresh validated samples and re-baseline reference statistics.
        5. **Shadow / Canary Deployment**: Validate challenger vs champion on recent unseen data, then roll out progressively (10% → 50% → 100%) with alerting enabled.
        """
    )
    st.info(
        f"Configured thresholds — PSI Warn: `{PSI_WARNING_THRESHOLD}`, PSI Drift: `{PSI_DRIFT_THRESHOLD}`, "
        f"Dataset Drift Share: `{DATASET_DRIFT_SHARE_THRESHOLD:.0%}`, Min Accuracy: `{ACCURACY_MIN_THRESHOLD:.0%}`."
    )
