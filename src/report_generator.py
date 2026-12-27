"""Static HTML monitoring report generator with embedded Matplotlib charts."""

from __future__ import annotations

import base64
import html
import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    ACCURACY_MIN_THRESHOLD,
    DATASET_DRIFT_SHARE_THRESHOLD,
    HTML_REPORT_PATH,
    PSI_DRIFT_THRESHOLD,
    PSI_WARNING_THRESHOLD,
    REPORTS_DIR,
)

# Clean, modern color palette
COLOR_REF = "#2563EB"       # Royal blue
COLOR_OK = "#10B981"        # Emerald green
COLOR_WARN = "#F59E0B"      # Amber
COLOR_CRIT = "#EF4444"      # Crimson red
COLOR_DARK = "#1E293B"      # Slate 800
COLOR_MUTED = "#64748B"     # Slate 500
COLOR_PURPLE = "#7C3AED"    # Violet
BATCH_COLORS = [COLOR_OK, COLOR_WARN, COLOR_CRIT, COLOR_PURPLE]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
    }
)


def _fig_to_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _plot_performance_trends(performance_df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    labels = [
        b.replace("baseline_cv", "Baseline\n(CV)")
        .replace("batch_1_no_drift", "Batch 1\n(No Drift)")
        .replace("batch_2_drift", "Batch 2\n(Drift)")
        .replace("batch_3_severe_drift", "Batch 3\n(Severe)")
        for b in performance_df["batch_id"]
    ]
    x = np.arange(len(labels))

    # Left panel: Accuracy, F1, Recall
    ax = axes[0]
    ax.plot(x, performance_df["accuracy"], marker="o", linewidth=2.4, markersize=8, color=COLOR_REF, label="Accuracy")
    ax.plot(x, performance_df["f1_score"], marker="s", linewidth=2.0, markersize=6, color=COLOR_OK, label="F1 Score")
    ax.plot(x, performance_df["recall"], marker="^", linewidth=2.0, markersize=6, color=COLOR_PURPLE, label="Recall")
    ax.axhline(
        ACCURACY_MIN_THRESHOLD,
        color=COLOR_CRIT,
        linestyle="--",
        linewidth=1.5,
        label=f"Min Accuracy ({ACCURACY_MIN_THRESHOLD:.2f})",
    )
    for xi, acc in zip(x, performance_df["accuracy"]):
        ax.annotate(
            f"{acc:.1%}",
            (xi, acc),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=COLOR_DARK,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0.0, 1.09)
    ax.set_ylabel("Score", fontsize=9.5, color=COLOR_DARK)
    ax.set_title("Model Performance Over Batches", fontsize=11.5, fontweight="bold", color=COLOR_DARK)
    ax.legend(loc="lower left", fontsize=8, frameon=True, facecolor="white")

    # Right panel: Error Rate & Prediction Drift PSI
    ax2 = axes[1]
    bars = ax2.bar(
        x - 0.18,
        performance_df["error_rate"],
        width=0.35,
        color=[COLOR_REF if i == 0 else (COLOR_OK if e < 0.10 else COLOR_CRIT) for i, e in enumerate(performance_df["error_rate"])],
        alpha=0.88,
        label="Error Rate",
    )
    ax2.bar(
        x + 0.18,
        performance_df["prediction_psi"].clip(upper=5.0),
        width=0.35,
        color=COLOR_WARN,
        alpha=0.85,
        label="Prediction PSI (clipped @ 5)",
    )
    for bar, val in zip(bars, performance_df["error_rate"]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.02,
            f"{val:.1%}",
            ha="center",
            va="bottom",
            fontsize=8,
            color=COLOR_DARK,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("Error Rate / PSI", fontsize=9.5, color=COLOR_DARK)
    ax2.set_title("Error Rate & Prediction Probability Shift", fontsize=11.5, fontweight="bold", color=COLOR_DARK)
    ax2.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white")

    fig.tight_layout(pad=1.8)
    return _fig_to_base64(fig)


def _plot_drift_summary(drift_summaries: List[dict]) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.0))
    batch_labels = [
        s["batch_id"]
        .replace("batch_1_no_drift", "Batch 1\n(No Drift)")
        .replace("batch_2_drift", "Batch 2\n(Drift)")
        .replace("batch_3_severe_drift", "Batch 3\n(Severe)")
        for s in drift_summaries
    ]
    x = np.arange(len(batch_labels))
    shares = [s["drift_share"] * 100.0 for s in drift_summaries]
    colors = [COLOR_CRIT if s["dataset_drift_detected"] else COLOR_OK for s in drift_summaries]

    # Left: Share of drifted features
    ax = axes[0]
    bars = ax.bar(x, shares, color=colors, width=0.52, alpha=0.9)
    ax.axhline(
        DATASET_DRIFT_SHARE_THRESHOLD * 100.0,
        color=COLOR_CRIT,
        linestyle="--",
        linewidth=1.6,
        label=f"Dataset Drift Threshold ({DATASET_DRIFT_SHARE_THRESHOLD:.0%})",
    )
    for bar, val, s in zip(bars, shares, drift_summaries):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.2,
            f"{val:.1f}%\n({s['n_drifted_features']}/{s['n_features']})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=COLOR_DARK,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(batch_labels, fontsize=9)
    ax.set_ylim(0, max(108, max(shares) + 18))
    ax.set_ylabel("Drifted Features (%)", fontsize=9.5, color=COLOR_DARK)
    ax.set_title("Share of Features Flagged for Drift", fontsize=11.5, fontweight="bold", color=COLOR_DARK)
    ax.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white")

    # Right: Mean PSI vs Max PSI
    ax2 = axes[1]
    mean_psi = [s["mean_psi"] for s in drift_summaries]
    max_psi = [s["max_psi"] for s in drift_summaries]
    w = 0.34
    ax2.bar(x - w / 2, mean_psi, width=w, color=COLOR_REF, alpha=0.9, label="Mean PSI")
    ax2.bar(x + w / 2, max_psi, width=w, color=COLOR_WARN, alpha=0.9, label="Max PSI")
    ax2.axhline(PSI_WARNING_THRESHOLD, color=COLOR_WARN, linestyle=":", linewidth=1.5, label=f"PSI Warning ({PSI_WARNING_THRESHOLD:.2f})")
    ax2.axhline(PSI_DRIFT_THRESHOLD, color=COLOR_CRIT, linestyle="--", linewidth=1.5, label=f"PSI Significant ({PSI_DRIFT_THRESHOLD:.2f})")
    ax2.set_xticks(x)
    ax2.set_xticklabels(batch_labels, fontsize=9)
    ax2.set_ylabel("PSI Value", fontsize=9.5, color=COLOR_DARK)
    ax2.set_title("Batch Mean & Maximum PSI", fontsize=11.5, fontweight="bold", color=COLOR_DARK)
    ax2.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white")

    fig.tight_layout(pad=1.8)
    return _fig_to_base64(fig)


def _plot_top_feature_psi(drift_df: pd.DataFrame) -> str:
    # Rank features by max PSI across batches
    top_features = (
        drift_df.groupby("feature")["psi"]
        .max()
        .sort_values(ascending=False)
        .head(12)
        .index.tolist()
    )
    subset = drift_df[drift_df["feature"].isin(top_features)].copy()
    pivot = subset.pivot(index="feature", columns="batch_id", values="psi").loc[top_features[::-1]]

    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    y = np.arange(len(pivot.index))
    batch_ids = list(pivot.columns)
    height = 0.78 / max(len(batch_ids), 1)

    for i, bid in enumerate(batch_ids):
        offset = (i - (len(batch_ids) - 1) / 2.0) * height
        ax.barh(
            y + offset,
            pivot[bid].values,
            height=height * 0.92,
            color=BATCH_COLORS[i % len(BATCH_COLORS)],
            alpha=0.9,
            label=bid,
        )

    ax.axvline(PSI_WARNING_THRESHOLD, color=COLOR_WARN, linestyle=":", linewidth=1.4, label=f"Warning ({PSI_WARNING_THRESHOLD:.2f})")
    ax.axvline(PSI_DRIFT_THRESHOLD, color=COLOR_CRIT, linestyle="--", linewidth=1.4, label=f"Significant Drift ({PSI_DRIFT_THRESHOLD:.2f})")
    ax.set_yticks(y)
    ax.set_yticklabels(pivot.index, fontsize=9)
    ax.set_xlabel("Population Stability Index (PSI)", fontsize=9.5, color=COLOR_DARK)
    ax.set_title("Top 12 Features by PSI Across Incoming Batches", fontsize=12, fontweight="bold", color=COLOR_DARK)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white")
    fig.tight_layout(pad=1.5)
    return _fig_to_base64(fig)


def _plot_feature_distributions(
    reference_df: pd.DataFrame,
    batches: Dict[str, pd.DataFrame],
    drift_df: pd.DataFrame,
) -> str:
    # Select top 4 drifted features using batch_2_drift (most representative shifted batch)
    ref_rank_df = drift_df[drift_df["batch_id"] == "batch_2_drift"]
    if ref_rank_df.empty:
        ref_rank_df = drift_df
    top4 = (
        ref_rank_df.sort_values("psi", ascending=False)["feature"]
        .drop_duplicates()
        .head(4)
        .tolist()
    )

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 6.8))
    axes_flat = axes.ravel()

    for ax, feat in zip(axes_flat, top4):
        ref_vals = reference_df[feat].dropna()
        ax.hist(
            ref_vals,
            bins=22,
            density=True,
            alpha=0.35,
            color=COLOR_REF,
            edgecolor=COLOR_REF,
            linewidth=0.8,
            label="Reference (Train)",
        )
        for i, (bid, bdf) in enumerate(batches.items()):
            cur_vals = bdf[feat].dropna()
            psi_row = drift_df[(drift_df["batch_id"] == bid) & (drift_df["feature"] == feat)]
            psi_txt = f" (PSI={psi_row['psi'].iloc[0]:.2f})" if not psi_row.empty else ""
            ax.hist(
                cur_vals,
                bins=22,
                density=True,
                histtype="step",
                linewidth=2.0,
                color=BATCH_COLORS[i % len(BATCH_COLORS)],
                label=f"{bid}{psi_txt}",
            )
        ax.set_title(feat, fontsize=10.5, fontweight="bold", color=COLOR_DARK)
        ax.set_ylabel("Density", fontsize=8.5, color=COLOR_MUTED)
        ax.legend(fontsize=7.3, loc="upper right", frameon=True, facecolor="white")

    fig.suptitle(
        "Distribution Shift Comparison — Top 4 Drifted Features (Reference vs Current Batches)",
        fontsize=12.5,
        fontweight="bold",
        color=COLOR_DARK,
        y=1.01,
    )
    fig.tight_layout(pad=1.6)
    return _fig_to_base64(fig)


def generate_html_report(
    reference_df: pd.DataFrame,
    batches: Dict[str, pd.DataFrame],
    drift_df: pd.DataFrame,
    drift_summaries: List[dict],
    performance_df: pd.DataFrame,
    alerts: List[dict],
    validation_results: List[dict] | None = None,
    recommendations: List[dict] | None = None,
    output_path: Path = HTML_REPORT_PATH,
) -> Path:
    """Build a self-contained static HTML monitoring report."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    perf_chart = _plot_performance_trends(performance_df)
    drift_chart = _plot_drift_summary(drift_summaries)
    psi_chart = _plot_top_feature_psi(drift_df)
    dist_chart = _plot_feature_distributions(reference_df, batches, drift_df)

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    baseline_acc = float(performance_df.iloc[0]["accuracy"])
    latest_acc = float(performance_df.iloc[-1]["accuracy"])
    n_drifted_batches = sum(1 for s in drift_summaries if s["dataset_drift_detected"])
    n_healthy_batches = len(drift_summaries) - n_drifted_batches
    n_critical_alerts = sum(1 for a in alerts if a["severity"] == "CRITICAL")

    perf_by_batch = {row["batch_id"]: row for _, row in performance_df.iterrows()}

    # Scenario cards HTML
    scenario_cards_html = []
    for s in drift_summaries:
        bid = s["batch_id"]
        p = perf_by_batch.get(bid, {})
        flagged = s["dataset_drift_detected"] or bool(p.get("performance_degraded", False))
        card_class = "card-crit" if s["status"] == "CRITICAL" else ("card-warn" if flagged else "card-ok")
        badge_class = "badge-crit" if s["status"] == "CRITICAL" else ("badge-warn" if flagged else "badge-ok")
        verdict = "FLAGGED — ACTION REQUIRED" if flagged else "NOT FLAGGED — HEALTHY"
        scenario_cards_html.append(
            f"""
            <div class="scenario-card {card_class}">
                <div class="scenario-head">
                    <span class="scenario-name">{html.escape(bid)}</span>
                    <span class="badge {badge_class}">{verdict}</span>
                </div>
                <div class="scenario-sub">{html.escape(s['scenario'])} &bull; {s['timestamp']} &bull; n={s['n_samples']}</div>
                <div class="scenario-metrics">
                    <div><span class="m-label">Drifted Features</span><span class="m-val">{s['n_drifted_features']}/{s['n_features']} ({s['drift_share']:.1%})</span></div>
                    <div><span class="m-label">Max / Mean PSI</span><span class="m-val">{s['max_psi']:.2f} / {s['mean_psi']:.2f}</span></div>
                    <div><span class="m-label">Accuracy</span><span class="m-val">{float(p.get('accuracy', 0)):.1%}</span></div>
                    <div><span class="m-label">F1 / Recall</span><span class="m-val">{float(p.get('f1_score', 0)):.1%} / {float(p.get('recall', 0)):.1%}</span></div>
                </div>
            </div>
            """
        )

    # Alert rows HTML
    if alerts:
        alert_rows_html = []
        for a in alerts:
            sev_cls = "badge-crit" if a["severity"] == "CRITICAL" else "badge-warn"
            alert_rows_html.append(
                f"""
                <tr>
                    <td><span class="badge {sev_cls}">{html.escape(a['severity'])}</span></td>
                    <td><code>{html.escape(a['batch_id'])}</code></td>
                    <td>{html.escape(a['category'])}</td>
                    <td><code>{html.escape(a['metric'])}</code></td>
                    <td>{a['value']:.4f}</td>
                    <td>{a['threshold']:.4f}</td>
                    <td>{html.escape(a['message'])}</td>
                </tr>
                """
            )
        alerts_table_body = "\n".join(alert_rows_html)
    else:
        alerts_table_body = '<tr><td colspan="7" style="text-align:center;color:#64748B;">No alerts triggered.</td></tr>'

    # Validation summary rows HTML
    val_rows_html = []
    for v in (validation_results or []):
        vst = str(v["status"])
        vcls = "badge-ok" if vst == "PASSED" else ("badge-warn" if vst == "WARNING" else "badge-crit")
        notes = "; ".join(v.get("issues", []) + v.get("warnings", [])) or "Schema, dtypes, nulls, infinities, and ranges OK"
        val_rows_html.append(
            f"""
            <tr>
                <td><code>{html.escape(str(v['batch_id']))}</code></td>
                <td>{int(v['n_samples'])}</td>
                <td>{int(v['total_missing_cells'])}</td>
                <td>{len(v['missing_columns'])}</td>
                <td>{len(v['infinite_value_columns'])}</td>
                <td><span class="badge {vcls}">{html.escape(vst)}</span></td>
                <td>{html.escape(notes)}</td>
            </tr>
            """
        )

    # Retraining recommendations HTML
    rec_cards_html = []
    for rec in (recommendations or []):
        prio = str(rec["priority"])
        rcls = "card-crit" if prio == "CRITICAL" else ("card-warn" if prio in {"HIGH", "MEDIUM"} else "card-ok")
        bcls = "badge-crit" if prio == "CRITICAL" else ("badge-warn" if prio in {"HIGH", "MEDIUM"} else "badge-ok")
        actions_li = "".join(f"<li>{html.escape(a)}</li>" for a in rec.get("recommended_actions", []))
        rec_cards_html.append(
            f"""
            <div class="scenario-card {rcls}">
                <div class="scenario-head">
                    <span class="scenario-name">{html.escape(rec['batch_id'])}</span>
                    <span class="badge {bcls}">{html.escape(rec['decision'])} ({prio})</span>
                </div>
                <p style="font-size:12.8px;color:#334155;margin:6px 0 8px;">{html.escape(rec['rationale'])}</p>
                <ul style="margin:0;padding-left:18px;font-size:12.5px;color:#334155;">{actions_li}</ul>
            </div>
            """
        )

    # Performance table HTML
    perf_rows_html = []
    for _, r in performance_df.iterrows():
        st = str(r["status"])
        st_cls = "badge-ok" if st in {"HEALTHY", "BASELINE"} else ("badge-crit" if st == "DEGRADED" else "badge-warn")
        perf_rows_html.append(
            f"""
            <tr>
                <td><code>{html.escape(str(r['batch_id']))}</code></td>
                <td>{html.escape(str(r['timestamp']))}</td>
                <td>{int(r['n_samples'])}</td>
                <td><strong>{float(r['accuracy']):.2%}</strong></td>
                <td>{float(r['error_rate']):.2%}</td>
                <td>{float(r['precision']):.2%}</td>
                <td>{float(r['recall']):.2%}</td>
                <td>{float(r['f1_score']):.2%}</td>
                <td>{float(r['roc_auc']):.4f}</td>
                <td>{float(r['prediction_psi']):.3f}</td>
                <td><span class="badge {st_cls}">{html.escape(st)}</span></td>
            </tr>
            """
        )

    # Feature drift detail rows HTML
    batch_options_html = ['<option value="ALL">All Batches</option>'] + [
        f'<option value="{html.escape(s["batch_id"])}">{html.escape(s["batch_id"])}</option>'
        for s in drift_summaries
    ]
    drift_sorted = drift_df.sort_values(["batch_id", "psi"], ascending=[True, False])
    drift_rows_html = []
    for _, r in drift_sorted.iterrows():
        status = str(r["psi_status"])
        st_cls = (
            "badge-crit"
            if status == "Significant Drift"
            else ("badge-warn" if status == "Moderate Drift" else "badge-ok")
        )
        flag_html = '<span class="badge badge-crit">YES</span>' if r["drift_detected"] else '<span class="badge badge-ok">NO</span>'
        p_fmt = f"{float(r['ks_p_value']):.2e}" if float(r["ks_p_value"]) < 0.001 else f"{float(r['ks_p_value']):.4f}"
        drift_rows_html.append(
            f"""
            <tr data-batch="{html.escape(str(r['batch_id']))}" data-drifted="{str(bool(r['drift_detected'])).lower()}">
                <td><code>{html.escape(str(r['batch_id']))}</code></td>
                <td><strong>{html.escape(str(r['feature']))}</strong></td>
                <td>{float(r['psi']):.4f}</td>
                <td><span class="badge {st_cls}">{html.escape(status)}</span></td>
                <td>{float(r['ks_statistic']):.4f}</td>
                <td>{p_fmt}</td>
                <td>{float(r['mean_shift_z']):+.2f}&sigma;</td>
                <td>{float(r['ref_mean']):.3f} &rarr; {float(r['cur_mean']):.3f}</td>
                <td>{flag_html}</td>
            </tr>
            """
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ML Model Monitoring &amp; Drift Detection Report</title>
<style>
  :root {{
    --bg: #F1F5F9;
    --surface: #FFFFFF;
    --text: #0F172A;
    --muted: #64748B;
    --border: #E2E8F0;
    --primary: #2563EB;
    --ok: #10B981;
    --warn: #F59E0B;
    --crit: #EF4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }}
  header {{
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
    color: #fff;
    padding: 32px 24px;
  }}
  .container {{
    max-width: 1280px;
    margin: 0 auto;
    padding: 0 20px;
  }}
  header h1 {{
    margin: 0 0 6px 0;
    font-size: 28px;
    font-weight: 700;
    letter-spacing: -0.02em;
  }}
  header p {{
    margin: 0;
    color: #CBD5E1;
    font-size: 14px;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 16px;
    margin: 24px 0;
  }}
  .kpi-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  }}
  .kpi-label {{
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    font-weight: 600;
  }}
  .kpi-value {{
    font-size: 28px;
    font-weight: 700;
    margin-top: 6px;
  }}
  .kpi-sub {{
    font-size: 12px;
    color: var(--muted);
    margin-top: 2px;
  }}
  section {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 22px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  }}
  section h2 {{
    margin: 0 0 6px 0;
    font-size: 19px;
    color: var(--text);
  }}
  .section-desc {{
    margin: 0 0 18px 0;
    font-size: 13.5px;
    color: var(--muted);
  }}
  .scenario-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
    gap: 16px;
  }}
  .scenario-card {{
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    border-left: 5px solid var(--muted);
    background: #F8FAFC;
  }}
  .card-ok {{ border-left-color: var(--ok); }}
  .card-warn {{ border-left-color: var(--warn); }}
  .card-crit {{ border-left-color: var(--crit); }}
  .scenario-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 4px;
  }}
  .scenario-name {{
    font-weight: 700;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 14px;
  }}
  .scenario-sub {{
    font-size: 12.5px;
    color: var(--muted);
    margin-bottom: 12px;
  }}
  .scenario-metrics {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px 12px;
    font-size: 12.5px;
  }}
  .m-label {{ display: block; color: var(--muted); font-size: 11px; }}
  .m-val {{ font-weight: 600; font-size: 14px; }}
  .badge {{
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.02em;
    white-space: nowrap;
  }}
  .badge-ok {{ background: #D1FAE5; color: #065F46; }}
  .badge-warn {{ background: #FEF3C7; color: #92400E; }}
  .badge-crit {{ background: #FEE2E2; color: #991B1B; }}
  .chart-img {{
    width: 100%;
    height: auto;
    border-radius: 8px;
    border: 1px solid var(--border);
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }}
  th, td {{
    padding: 9px 10px;
    text-align: left;
    border-bottom: 1px solid var(--border);
  }}
  th {{
    background: #F8FAFC;
    font-weight: 600;
    color: #334155;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    position: sticky;
    top: 0;
  }}
  tr:hover td {{ background: #F8FAFC; }}
  .table-wrap {{
    overflow-x: auto;
    max-height: 460px;
    overflow-y: auto;
    border: 1px solid var(--border);
    border-radius: 8px;
  }}
  .controls {{
    display: flex;
    gap: 12px;
    align-items: center;
    margin-bottom: 12px;
    flex-wrap: wrap;
    font-size: 13px;
  }}
  select, input[type="text"] {{
    padding: 6px 10px;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    font-size: 13px;
    background: #fff;
  }}
  .playbook-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 14px;
  }}
  .play-step {{
    background: #F8FAFC;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px;
  }}
  .play-step h3 {{
    margin: 0 0 6px 0;
    font-size: 14px;
    color: #1E3A8A;
  }}
  .play-step p {{
    margin: 0;
    font-size: 12.8px;
    color: #334155;
  }}
  footer {{
    text-align: center;
    color: var(--muted);
    font-size: 12.5px;
    padding: 12px 0 32px;
  }}
  code {{
    background: #F1F5F9;
    padding: 2px 5px;
    border-radius: 4px;
    font-size: 12px;
  }}
</style>
</head>
<body>
<header>
  <div class="container">
    <h1>ML Model Monitoring &amp; Drift Detection Report</h1>
    <p>Breast Cancer Wisconsin Classifier &bull; Quantitative Drift (PSI + KS Test) &amp; Performance Monitoring &bull; Generated {generated_at}</p>
  </div>
</header>

<div class="container">
  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">Batches Monitored</div>
      <div class="kpi-value">{len(drift_summaries)}</div>
      <div class="kpi-sub">{n_healthy_batches} healthy &bull; {n_drifted_batches} drifted</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Baseline Accuracy (CV)</div>
      <div class="kpi-value" style="color:var(--primary);">{baseline_acc:.1%}</div>
      <div class="kpi-sub">5-fold stratified out-of-fold</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Latest Batch Accuracy</div>
      <div class="kpi-value" style="color:{'var(--crit)' if latest_acc < ACCURACY_MIN_THRESHOLD else 'var(--ok)'};">{latest_acc:.1%}</div>
      <div class="kpi-sub">Threshold: &ge; {ACCURACY_MIN_THRESHOLD:.0%}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Alerts Triggered</div>
      <div class="kpi-value" style="color:{'var(--crit)' if n_critical_alerts else 'var(--ok)'};">{len(alerts)}</div>
      <div class="kpi-sub">{n_critical_alerts} critical severity</div>
    </div>
  </div>

  <section>
    <h2>1. Data Validation Summary</h2>
    <p class="section-desc">Pre-drift quality checks executed on every incoming batch (non-empty check, schema alignment, numeric dtypes, missing-value ratio, infinities, and range sanity).</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Batch</th><th>Samples</th><th>Missing Cells</th><th>Missing Cols</th><th>Inf Cols</th><th>Status</th><th>Details</th>
          </tr>
        </thead>
        <tbody>
          {"".join(val_rows_html) if val_rows_html else '<tr><td colspan="7" style="text-align:center;color:#64748B;">No validation results provided.</td></tr>'}
        </tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>2. Scenario Verdicts (Flagged vs. Not Flagged)</h2>
    <p class="section-desc">Comparison of unseen i.i.d. data (<code>batch_1_no_drift</code>) against deliberately shifted production batches (<code>batch_2_drift</code>, <code>batch_3_severe_drift</code>).</p>
    <div class="scenario-grid">
      {"".join(scenario_cards_html)}
    </div>
  </section>

  <section>
    <h2>3. Model Performance Trends Over Batches</h2>
    <p class="section-desc">Accuracy, F1 score, and recall tracked across simulated time alongside the minimum SLA threshold ({ACCURACY_MIN_THRESHOLD:.0%}), error rate, and prediction probability PSI.</p>
    <img class="chart-img" src="data:image/png;base64,{perf_chart}" alt="Performance trends chart">
    <div class="table-wrap" style="margin-top:16px;">
      <table>
        <thead>
          <tr>
            <th>Batch</th><th>Timestamp</th><th>Samples</th><th>Accuracy</th><th>Error Rate</th>
            <th>Precision</th><th>Recall</th><th>F1 Score</th><th>ROC-AUC</th><th>Pred PSI</th><th>Status</th>
          </tr>
        </thead>
        <tbody>
          {"".join(perf_rows_html)}
        </tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>4. Data Drift Summary &amp; Feature PSI</h2>
    <p class="section-desc">Dataset-level drift is flagged when &ge; {DATASET_DRIFT_SHARE_THRESHOLD:.0%} of features trigger drift (<code>PSI &ge; {PSI_DRIFT_THRESHOLD:.2f}</code> or <code>KS p &lt; 0.05</code> with <code>PSI &ge; {PSI_WARNING_THRESHOLD:.2f}</code>).</p>
    <img class="chart-img" src="data:image/png;base64,{drift_chart}" alt="Data drift summary chart">
    <img class="chart-img" style="margin-top:16px;" src="data:image/png;base64,{psi_chart}" alt="Top drifted features PSI chart">
  </section>

  <section>
    <h2>5. Distribution Shift Visuals (Top Drifted Features)</h2>
    <p class="section-desc">Reference training distribution (filled blue) overlaid with each incoming batch (step outlines).</p>
    <img class="chart-img" src="data:image/png;base64,{dist_chart}" alt="Feature distribution comparison">
  </section>

  <section>
    <h2>6. Triggered Alerts Log</h2>
    <p class="section-desc">Persisted in <code>logs/monitoring.log</code> and <code>reports/alerts.json</code>. Supports optional Slack webhook dispatch via <code>SLACK_WEBHOOK_URL</code>.</p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Severity</th><th>Batch</th><th>Category</th><th>Metric</th><th>Value</th><th>Threshold</th><th>Message</th>
          </tr>
        </thead>
        <tbody>
          {alerts_table_body}
        </tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>7. Feature-Level Drift Metrics Table</h2>
    <div class="controls">
      <label>Batch:
        <select id="batchFilter" onchange="filterDriftTable()">
          {"".join(batch_options_html)}
        </select>
      </label>
      <label><input type="checkbox" id="driftedOnly" onchange="filterDriftTable()"> Drifted features only</label>
      <input type="text" id="featureSearch" placeholder="Search feature..." oninput="filterDriftTable()">
    </div>
    <div class="table-wrap">
      <table id="driftTable">
        <thead>
          <tr>
            <th>Batch</th><th>Feature</th><th>PSI</th><th>PSI Status</th>
            <th>KS Stat</th><th>KS p-value</th><th>Mean Shift</th><th>Ref &rarr; Cur Mean</th><th>Flagged</th>
          </tr>
        </thead>
        <tbody>
          {"".join(drift_rows_html)}
        </tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>8. Retraining Recommendations (Per Batch)</h2>
    <p class="section-desc">Automated decision combining data validation, drift detection, and performance monitoring outcomes.</p>
    <div class="scenario-grid">
      {"".join(rec_cards_html) if rec_cards_html else '<p style="color:#64748B;">No recommendations generated.</p>'}
    </div>
  </section>

  <section>
    <h2>9. Real-World Remediation Playbook</h2>
    <p class="section-desc">Automated response workflow when drift or degradation alerts fire in production.</p>
    <div class="playbook-grid">
      <div class="play-step">
        <h3>1. Triage &amp; Root-Cause</h3>
        <p>Verify whether alerts stem from upstream ETL bugs, sensor/schema changes, or genuine population shift by inspecting top PSI features and data quality checks.</p>
      </div>
      <div class="play-step">
        <h3>2. Protect Production</h3>
        <p>Temporarily fall back to a rule-based safeguard, flag low-confidence predictions for human review, or route traffic to the previous validated model version.</p>
      </div>
      <div class="play-step">
        <h3>3. Curate Data &amp; Retrain (ML-15)</h3>
        <p>Collect verified recent labels, merge them with historical reference data, and trigger the automated ML-15 retraining pipeline with refreshed feature statistics.</p>
      </div>
      <div class="play-step">
        <h3>4. Validate &amp; Canary Rollout</h3>
        <p>Run champion vs. challenger evaluation on unseen recent slices. Deploy via shadow/canary rollout (10% &rarr; 50% &rarr; 100%) and update the drift reference baseline.</p>
      </div>
    </div>
  </section>
</div>

<footer>
  ML-16 Model Monitoring &amp; Drift Detection &bull; Self-contained report generated from quantitative PSI &amp; KS tests.
</footer>

<script>
function filterDriftTable() {{
  const batch = document.getElementById('batchFilter').value;
  const driftedOnly = document.getElementById('driftedOnly').checked;
  const query = document.getElementById('featureSearch').value.toLowerCase();
  const rows = document.querySelectorAll('#driftTable tbody tr');
  rows.forEach(row => {{
    const rowBatch = row.getAttribute('data-batch');
    const rowDrifted = row.getAttribute('data-drifted') === 'true';
    const featureText = row.cells[1].textContent.toLowerCase();
    const matchBatch = (batch === 'ALL' || rowBatch === batch);
    const matchDrift = (!driftedOnly || rowDrifted);
    const matchQuery = featureText.includes(query);
    row.style.display = (matchBatch && matchDrift && matchQuery) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path
