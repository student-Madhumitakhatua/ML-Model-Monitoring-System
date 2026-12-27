"""Unit and integration tests for the ML model monitoring system."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.alert_system import evaluate_alerts
from src.config import (
    ACCURACY_MIN_THRESHOLD,
    ALERTS_REPORT_PATH,
    DRIFT_REPORT_PATH,
    HTML_REPORT_PATH,
    LOG_FILE_PATH,
    MODEL_PATH,
    PERFORMANCE_REPORT_PATH,
    PSI_DRIFT_THRESHOLD,
    REFERENCE_DATA_PATH,
    RETRAINING_REPORT_PATH,
    VALIDATION_REPORT_PATH,
)
from src.data_validator import validate_batch
from src.drift_detection import calculate_psi, classify_psi, detect_feature_drift
from src.monitoring_pipeline import run_pipeline
from src.retraining_advisor import generate_retraining_recommendations


class TestDriftCalculations(unittest.TestCase):
    def test_psi_identical_distributions_is_near_zero(self) -> None:
        rng = np.random.default_rng(7)
        data = rng.normal(loc=10.0, scale=2.0, size=500)
        psi = calculate_psi(data, data)
        self.assertLess(psi, 0.01)

    def test_psi_similar_distributions_below_warning(self) -> None:
        rng = np.random.default_rng(12)
        ref = rng.normal(loc=0.0, scale=1.0, size=1000)
        cur = rng.normal(loc=0.02, scale=1.01, size=1000)
        psi = calculate_psi(ref, cur)
        self.assertLess(psi, 0.10)

    def test_psi_shifted_distributions_exceeds_threshold(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.normal(loc=0.0, scale=1.0, size=500)
        cur = rng.normal(loc=2.5, scale=1.3, size=500)
        psi = calculate_psi(ref, cur)
        self.assertGreaterEqual(psi, PSI_DRIFT_THRESHOLD)
        self.assertEqual(classify_psi(psi), "Significant Drift")

    def test_psi_constant_feature_safe(self) -> None:
        ref = np.full(100, 5.0)
        cur = np.full(100, 5.0)
        self.assertEqual(calculate_psi(ref, cur), 0.0)

    def test_detect_feature_drift_distinguishes_shift(self) -> None:
        rng = np.random.default_rng(99)
        ref_df = pd.DataFrame(
            {
                "f1": rng.normal(0, 1, 300),
                "f2": rng.normal(10, 2, 300),
                "target": rng.integers(0, 2, 300),
            }
        )
        same_df = pd.DataFrame(
            {
                "f1": rng.normal(0, 1, 300),
                "f2": rng.normal(10, 2, 300),
                "target": rng.integers(0, 2, 300),
            }
        )
        shifted_df = pd.DataFrame(
            {
                "f1": rng.normal(3.0, 1.4, 300),
                "f2": rng.normal(16.0, 2.5, 300),
                "target": rng.integers(0, 2, 300),
            }
        )

        _, same_summary = detect_feature_drift(ref_df, same_df, batch_id="same")
        _, shift_summary = detect_feature_drift(ref_df, shifted_df, batch_id="shifted")

        self.assertFalse(same_summary["dataset_drift_detected"])
        self.assertTrue(shift_summary["dataset_drift_detected"])
        self.assertEqual(shift_summary["n_drifted_features"], 2)


class TestAlertSystem(unittest.TestCase):
    def test_alert_triggers_on_drift_and_degradation_only(self) -> None:
        drift_summaries = [
            {
                "batch_id": "batch_ok",
                "n_features": 10,
                "n_drifted_features": 0,
                "drift_share": 0.0,
                "max_psi": 0.04,
                "top_drifted_features": ["f1"],
            },
            {
                "batch_id": "batch_bad",
                "n_features": 10,
                "n_drifted_features": 6,
                "drift_share": 0.6,
                "max_psi": 1.85,
                "top_drifted_features": ["f1", "f2", "f3"],
            },
        ]
        perf_df = pd.DataFrame(
            [
                {
                    "batch_id": "baseline_cv",
                    "accuracy": 0.97,
                    "accuracy_drop_vs_baseline": 0.0,
                    "f1_score": 0.97,
                    "recall": 0.97,
                    "prediction_psi": 0.0,
                },
                {
                    "batch_id": "batch_ok",
                    "accuracy": 0.96,
                    "accuracy_drop_vs_baseline": 0.01,
                    "f1_score": 0.96,
                    "recall": 0.96,
                    "prediction_psi": 0.03,
                },
                {
                    "batch_id": "batch_bad",
                    "accuracy": 0.72,
                    "accuracy_drop_vs_baseline": 0.25,
                    "f1_score": 0.70,
                    "recall": 0.65,
                    "prediction_psi": 1.20,
                },
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "test_monitoring.log"
            alerts_file = Path(tmpdir) / "test_alerts.json"
            alerts = evaluate_alerts(
                drift_summaries=drift_summaries,
                performance_df=perf_df,
                log_path=log_file,
                alerts_json_path=alerts_file,
                overwrite_log=True,
            )

            self.assertTrue(log_file.exists())
            self.assertTrue(alerts_file.exists())
            ok_alerts = [a for a in alerts if a["batch_id"] == "batch_ok"]
            bad_alerts = [a for a in alerts if a["batch_id"] == "batch_bad"]
            self.assertEqual(len(ok_alerts), 0)
            self.assertGreaterEqual(len(bad_alerts), 3)
            self.assertIn("CRITICAL", {a["severity"] for a in bad_alerts})
            log_text = log_file.read_text(encoding="utf-8")
            self.assertIn("CRITICAL", log_text)
            self.assertIn("batch_bad", log_text)


class TestDataValidationAndRetraining(unittest.TestCase):
    def test_validate_batch_passes_clean_data(self) -> None:
        ref = pd.DataFrame({"f1": [1.0, 2.0, 3.0], "f2": [0.1, 0.2, 0.3], "target": [0, 1, 0]})
        cur = pd.DataFrame({"f1": [1.2, 2.1, 2.9], "f2": [0.15, 0.25, 0.35], "target": [0, 1, 1]})
        res = validate_batch(ref, cur, batch_id="clean")
        self.assertTrue(res["passed"])
        self.assertEqual(res["status"], "PASSED")

    def test_validate_batch_catches_schema_nulls_and_infs(self) -> None:
        ref = pd.DataFrame({"f1": [1.0, 2.0, 3.0], "f2": [0.1, 0.2, 0.3], "target": [0, 1, 0]})
        bad = pd.DataFrame({"f1": [np.nan, np.inf, 2.0], "target": [0, 1, 0]})
        res = validate_batch(ref, bad, batch_id="corrupted")
        self.assertFalse(res["passed"])
        self.assertEqual(res["status"], "FAILED")
        self.assertEqual(res["missing_columns"], ["f2"])
        self.assertIn("f1", res["infinite_value_columns"])

    def test_retraining_recommendation_decisions(self) -> None:
        val_results = [
            {"batch_id": "ok_batch", "passed": True, "status": "PASSED", "issues": []},
            {"batch_id": "drift_batch", "passed": True, "status": "PASSED", "issues": []},
            {"batch_id": "bad_schema", "passed": False, "status": "FAILED", "issues": ["missing col"]},
        ]
        drift_summaries = [
            {"batch_id": "ok_batch", "dataset_drift_detected": False, "drift_share": 0.0, "top_drifted_features": []},
            {"batch_id": "drift_batch", "dataset_drift_detected": True, "drift_share": 0.6, "top_drifted_features": ["f1"]},
            {"batch_id": "bad_schema", "dataset_drift_detected": True, "drift_share": 0.5, "top_drifted_features": ["f1"]},
        ]
        perf_df = pd.DataFrame(
            [
                {"batch_id": "baseline_cv", "accuracy": 0.97, "f1_score": 0.97, "performance_degraded": False},
                {"batch_id": "ok_batch", "accuracy": 0.98, "f1_score": 0.98, "performance_degraded": False},
                {"batch_id": "drift_batch", "accuracy": 0.72, "f1_score": 0.70, "performance_degraded": True},
                {"batch_id": "bad_schema", "accuracy": 0.60, "f1_score": 0.55, "performance_degraded": True},
            ]
        )
        recs = {
            r["batch_id"]: r
            for r in generate_retraining_recommendations(val_results, drift_summaries, perf_df, save_path=None)
        }
        self.assertEqual(recs["ok_batch"]["decision"], "CONTINUE_MONITORING")
        self.assertFalse(recs["ok_batch"]["retrain_required"])
        self.assertEqual(recs["drift_batch"]["decision"], "TRIGGER_RETRAINING_ML15")
        self.assertTrue(recs["drift_batch"]["retrain_required"])
        self.assertEqual(recs["bad_schema"]["decision"], "FIX_UPSTREAM_DATA")
        self.assertFalse(recs["bad_schema"]["retrain_required"])


class TestEndToEndPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.result = run_pipeline(force_retrain=False, regenerate_data=False, skip_report=False)

    def test_expected_artifacts_exist(self) -> None:
        for path in [
            REFERENCE_DATA_PATH,
            MODEL_PATH,
            DRIFT_REPORT_PATH,
            PERFORMANCE_REPORT_PATH,
            VALIDATION_REPORT_PATH,
            RETRAINING_REPORT_PATH,
            ALERTS_REPORT_PATH,
            LOG_FILE_PATH,
            HTML_REPORT_PATH,
        ]:
            self.assertTrue(path.exists(), f"Missing expected artifact: {path}")
            self.assertGreater(path.stat().st_size, 0, f"Empty artifact: {path}")

    def test_scenarios_flagged_correctly(self) -> None:
        summaries = {s["batch_id"]: s for s in self.result["drift_summaries"]}
        perf_df = self.result["performance_df"]
        perf_map = {r["batch_id"]: r for _, r in perf_df.iterrows()}

        # Batch 1: no drift, healthy performance
        self.assertFalse(summaries["batch_1_no_drift"]["dataset_drift_detected"])
        self.assertFalse(bool(perf_map["batch_1_no_drift"]["performance_degraded"]))
        self.assertGreaterEqual(float(perf_map["batch_1_no_drift"]["accuracy"]), ACCURACY_MIN_THRESHOLD)

        # Batch 2: drifted AND degraded performance
        self.assertTrue(summaries["batch_2_drift"]["dataset_drift_detected"])
        self.assertTrue(bool(perf_map["batch_2_drift"]["performance_degraded"]))
        self.assertLess(float(perf_map["batch_2_drift"]["accuracy"]), ACCURACY_MIN_THRESHOLD)

        # Batch 3: severe drift AND degraded performance
        self.assertTrue(summaries["batch_3_severe_drift"]["dataset_drift_detected"])
        self.assertTrue(bool(perf_map["batch_3_severe_drift"]["performance_degraded"]))
        self.assertLess(
            float(perf_map["batch_3_severe_drift"]["accuracy"]),
            float(perf_map["batch_2_drift"]["accuracy"]),
        )

    def test_alerts_triggered_for_drifted_batches_only(self) -> None:
        alerts = json.loads(ALERTS_REPORT_PATH.read_text(encoding="utf-8"))
        b1_alerts = [a for a in alerts if a["batch_id"] == "batch_1_no_drift"]
        b2_alerts = [a for a in alerts if a["batch_id"] == "batch_2_drift"]
        b3_alerts = [a for a in alerts if a["batch_id"] == "batch_3_severe_drift"]

        self.assertEqual(len(b1_alerts), 0)
        self.assertGreater(len(b2_alerts), 0)
        self.assertGreater(len(b3_alerts), 0)

    def test_html_report_contains_key_sections(self) -> None:
        html = HTML_REPORT_PATH.read_text(encoding="utf-8")
        self.assertIn("Data Validation Summary", html)
        self.assertIn("Retraining Recommendations", html)
        self.assertIn("TRIGGER_RETRAINING_ML15", html)
        self.assertIn("CONTINUE_MONITORING", html)
        self.assertIn("batch_1_no_drift", html)
        self.assertIn("batch_2_drift", html)
        self.assertIn("NOT FLAGGED", html)
        self.assertIn("FLAGGED", html)
        self.assertIn("data:image/png;base64,", html)


if __name__ == "__main__":
    unittest.main()
