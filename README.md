# ML Model Monitoring and Drift Detection

An end-to-end **post-deployment model monitoring system** that quantitatively detects **data drift**, **prediction probability drift**, and **model performance degradation** across simulated production batches — complete with threshold-based alerting, a self-contained static HTML dashboard report, an interactive Streamlit dashboard, and automated tests.

---

## Architecture

```text
        Reference Training Data
                  |
                  v
          Current New Data
                  |
                  v
           Data Validation          -> src/data_validator.py (reports/validation_report.json)
                  |
                  v
          Data Drift Detection      -> src/drift_detection.py (PSI + KS + Wasserstein)
                  |
          +-------+-------+
          |               |
       No Drift        Drift Found
          |               |
          v               v
      Continue       Generate Alert -> src/alert_system.py (logs/monitoring.log + Slack)
          |               |
          +-------+-------+
                  |
                  v
        Model Performance Check     -> src/performance_monitor.py
                  |
                  v
        Accuracy / F1 Monitoring
                  |
                  v
          Performance Alert         -> src/alert_system.py (reports/alerts.json)
                  |
                  v
        Dashboard & Reports         -> src/report_generator.py + dashboard/app.py
                  |
                  v
       Retraining Recommendation    -> src/retraining_advisor.py (reports/retraining_recommendations.json)
```

---

## Project Structure

```text
ML-16 model monitoring/
├── data/
│   ├── reference/
│   │   ├── reference_data.csv        # 60% stratified training/reference set (n=341)
│   │   └── holdout_pool.csv          # 40% unseen holdout pool (n=228)
│   └── current/
│       ├── batch_1_no_drift.csv      # Unseen i.i.d. data (no drift)
│       ├── batch_2_drift.csv         # Moderate-high covariate shift
│       └── batch_3_severe_drift.csv  # Severe domain & sensor drift
├── models/
│   └── breast_cancer_model.pkl       # Trained sklearn Pipeline (scaler + classifier)
├── src/
│   ├── config.py                     # Paths, seed, and statistical thresholds
│   ├── data_loader.py                # Dataset loading, splitting, CV baseline, model training
│   ├── data_simulator.py             # Incoming production batch simulator
│   ├── data_validator.py             # Pre-drift schema, dtype, null, inf, & range checks
│   ├── drift_detection.py            # PSI, two-sample KS test, normalized Wasserstein
│   ├── performance_monitor.py        # Batch performance & prediction probability drift
│   ├── alert_system.py               # Logging, JSON alert export, optional Slack webhook
│   ├── retraining_advisor.py         # Per-batch retraining recommendation engine
│   ├── report_generator.py           # Self-contained HTML report with embedded charts
│   └── monitoring_pipeline.py        # End-to-end CLI orchestrator
├── dashboard/
│   └── app.py                        # Interactive Streamlit monitoring dashboard
├── reports/
│   ├── baseline_metrics.json         # Honest 5-fold stratified CV baseline
│   ├── validation_report.json        # Batch-level data validation results
│   ├── drift_report.csv              # Feature-level drift metrics for every batch
│   ├── performance_report.csv        # Batch-level performance & confusion matrix stats
│   ├── alerts.json                   # Structured triggered alert records
│   ├── retraining_recommendations.json # Per-batch retraining/remediation decisions
│   └── monitoring_report.html        # Standalone HTML report (no external CDN required)
├── logs/
│   └── monitoring.log                # Timestamped INFO/WARNING/CRITICAL alert log
├── tests/
│   └── test_monitoring.py            # Unit & end-to-end verification tests
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quantitative Methodology & Thresholds

Rather than eyeballing plots, every drift and degradation decision is backed by reproducible statistical tests defined in [`src/config.py`](src/config.py):

### 1. Population Stability Index (PSI)
Quantile bin edges are fitted on the reference distribution with `(-∞, +∞)` outer bounds so extreme out-of-range values are captured in tail bins. Zero-count bins are smoothed with $\epsilon = 10^{-6}$ and renormalized before computing:

$$\text{PSI} = \sum_{i=1}^{B} (p_i - q_i) \ln\left(\frac{p_i}{q_i}\right)$$

| PSI Range | Interpretation |
| :--- | :--- |
| `< 0.10` | No significant shift |
| `0.10 – 0.20` | Moderate shift (warning / watch) |
| `>= 0.20` | Significant drift (flagged) |

### 2. Two-Sample Kolmogorov-Smirnov (KS) Test
Computed via `scipy.stats.ks_2samp` at significance level $\alpha = 0.05$. A feature is flagged as drifted when:
- `PSI >= 0.20`, **OR**
- `KS p-value < 0.05` **AND** `PSI >= 0.10` (prevents flagging trivial noise shifts on large samples).

### 3. Batch-Level & Performance Thresholds

| Rule | Threshold | Action |
| :--- | :--- | :--- |
| Dataset Drift Share | `>= 30%` of features drifted | Flag batch (`WARNING` / `CRITICAL` at `>= 50%`) |
| Prediction Drift (`prediction_psi`) | `>= 0.10` warn / `>= 0.20` critical | Trigger `PREDICTION_DRIFT` alert |
| Minimum Accuracy | `< 90.0%` | Trigger `CRITICAL` `PERFORMANCE` alert |
| Accuracy Drop vs. Baseline | `>= 5.0 percentage points` | Trigger `WARNING` / `CRITICAL` alert |
| Minimum F1 / Recall | `< 88.0%` | Trigger `CRITICAL` `PERFORMANCE` alert |

---

## Verified Results

Baseline performance is measured using **5-fold stratified out-of-fold CV** on the reference split (`n=341`) to avoid in-sample overfitting.

| Batch | Scenario | Drifted Features | Mean PSI | Max PSI | Accuracy | F1 Score | Recall | ROC-AUC | Pred PSI | Alerts | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_cv` | 5-Fold CV Baseline | — | — | — | **97.07%** | 97.69% | 98.60% | 0.9896 | 0.000 | — | BASELINE |
| `batch_1_no_drift` | Unseen i.i.d. data | **0/30 (0.0%)** | 0.061 | 0.104 | **99.12%** | 99.30% | 99.30% | 0.9989 | 0.049 | **0** | **NOT FLAGGED** |
| `batch_2_drift` | Moderate-high covariate shift | **16/30 (53.3%)** | 0.736 | 3.323 | **75.00%** | 75.11% | 60.14% | 0.9986 | 0.898 | **5 (CRITICAL)** | **FLAGGED** |
| `batch_3_severe_drift` | Severe domain & sensor drift | **30/30 (100.0%)** | 1.452 | 3.518 | **53.51%** | 41.11% | 25.87% | 0.9798 | 1.504 | **5 (CRITICAL)** | **FLAGGED** |

**Key takeaway:** In `batch_2_drift`, ROC-AUC stays high (`0.9986`) even as **accuracy collapses to 75.00%** and **recall plunges from 98.60% to 60.14%**. This illustrates a classic real-world failure mode: covariate shift pushes feature values across the decision boundary, breaking calibration and causing dangerous false negatives even when ranking ability looks healthy.

---

## How to Run

### 1. Run the full monitoring pipeline
```bash
python -m src.monitoring_pipeline
```
Optional flags:
```bash
python -m src.monitoring_pipeline --force-retrain --regenerate-data
```

Outputs generated:
- `reports/validation_report.json`
- `reports/drift_report.csv`
- `reports/performance_report.csv`
- `reports/alerts.json`
- `reports/retraining_recommendations.json`
- `logs/monitoring.log`
- `reports/monitoring_report.html` (open directly in any web browser)

### 2. Optional Slack webhook alerting
Set `SLACK_WEBHOOK_URL` before running the pipeline to automatically dispatch `WARNING` and `CRITICAL` alerts:
```bash
set SLACK_WEBHOOK_URL=https://hooks.slack.com/services/...
python -m src.monitoring_pipeline
```

### 3. Launch the interactive Streamlit dashboard
```bash
pip install streamlit
streamlit run dashboard/app.py
```

### 4. Run automated tests
```bash
python -m unittest discover -s tests -v
```
*(13/13 unit and end-to-end integration tests pass.)*

---

## Real-World Remediation Workflow (When Drift Is Detected)

Triggering an alert is only half of model monitoring. In a production ML system, I would execute the following structured remediation playbook:

1. **Triage & Root-Cause Analysis (Minutes – Hours)**
   - Inspect the exact triggered alerts (`DATA_DRIFT`, `PREDICTION_DRIFT`, `PERFORMANCE`) and top drifted features (`worst_area`, `worst_concavity`, `area_error`, etc.).
   - Rule out **upstream data engineering bugs** first: schema changes, missing/null spikes, unit conversions (e.g., mm vs. cm), broken feature pipelines, or uncalibrated imaging/sensor hardware.
   - Distinguish **covariate shift** ($P(X)$ changes while $P(Y|X)$ holds) from **concept drift** ($P(Y|X)$ itself shifts) by auditing recent labeled samples.

2. **Immediate Production Safeguards (If SLA Is Breached)**
   - If accuracy or recall drops below critical thresholds (as in `batch_2_drift` and `batch_3_severe_drift`), route low-confidence or out-of-distribution inputs to **human-in-the-loop review** rather than serving silent false negatives.
   - If drift came from a recent upstream pipeline or model change, roll back to the last validated version or apply a temporary rule-based fallback.

3. **Data Curation & Labeling**
   - Sample representative records from the drifted slice (prioritizing uncertain and high-impact cases) for ground-truth verification.
   - Run automated data quality validation (range checks, null checks, distribution assertions) before allowing new data into training storage.

4. **Automated Retraining via the ML-15 Pipeline**
   - Trigger the automated **ML-15 retraining pipeline** using a curated window combining relevant historical data and verified recent samples (avoiding blind full-history weighting that suppresses recent patterns).
   - Re-fit preprocessing (`StandardScaler`), tune hyperparameters and **decision threshold** (especially critical in healthcare where recall matters heavily), and log dataset/model lineage and metrics in the experiment tracker.

5. **Champion vs. Challenger Validation**
   - Evaluate the newly trained challenger against the current production champion on:
     - A held-out **recent** time-ordered test slice,
     - A **historical regression** slice (to confirm no catastrophic forgetting), and
     - Per-slice error rates and calibration curves.

6. **Shadow / Canary Rollout & Re-Baselining**
   - Deploy in **shadow mode** first (log predictions without serving), then ramp traffic progressively (**canary: 10% → 50% → 100%**) while watching latency, error rate, and prediction PSI.
   - Once promoted, **update the drift reference dataset** to the new training distribution, archive the previous baseline, and document the incident post-mortem so alert thresholds stay tuned against both alert fatigue and missed regressions.
