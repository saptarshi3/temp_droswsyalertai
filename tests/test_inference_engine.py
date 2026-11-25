"""Automated Test Suite for ModelInferenceEngine and Live CV Integration.

Tests:
  - ModelInferenceEngine initialization with Random Forest dictionary package.
  - ModelInferenceEngine initialization with PMTFF v2 neural weights.
  - 38-feature schema validation and NaN sanitization.
  - 30-second window warmup progress calculation.
  - End-to-end DriverMonitor integration with distinct Heuristic vs ML telemetry.
  - Visual overlay generation (eye contours, 3D axes, HUD).
"""

import os
import sys
import unittest
from pathlib import Path

# Add project root to path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np

from ml.inference_engine import ModelInferenceEngine, CLASS_NAMES
from ml.pmtff_v2.dynamics import FEATURE_COLS
from ml.pmtff_v2.streaming import StreamingFeatureAggregator
from detector import DriverMonitor


class TestModelInferenceEngine(unittest.TestCase):
    def test_random_forest_loading_and_prediction(self):
        """Verify that dictionary-wrapped Random Forest loads and predicts correctly."""
        engine = ModelInferenceEngine(model_type="random_forest")
        self.assertTrue(engine.is_loaded)
        self.assertIn("Random Forest", engine.model_name)
        self.assertEqual(len(engine.feature_cols), 38)
        self.assertEqual(engine.feature_cols, FEATURE_COLS)

        # Predict with valid 38D vector
        dummy_feat = np.ones(38) * 0.5
        res = engine.predict_window(dummy_feat, tracking_quality=0.99)

        self.assertEqual(res["status"], "PREDICTING")
        self.assertIn(res["predicted_class_name"], CLASS_NAMES)
        self.assertIn(res["predicted_class_idx"], [0, 1, 2])
        self.assertGreaterEqual(res["confidence"], 0.0)
        self.assertLessEqual(res["confidence"], 1.0)
        self.assertEqual(len(res["probabilities"]), 3)
        self.assertAlmostEqual(sum(res["probabilities"].values()), 1.0, places=3)

    def test_pmtff_v2_loading_and_prediction(self):
        """Verify that PMTFF v2 neural model loads and predicts through dynamics pipeline."""
        engine = ModelInferenceEngine(model_type="pmtff_v2")
        self.assertTrue(engine.is_loaded)
        self.assertIn("PMTFF v2", engine.model_name)

        dummy_feat = np.zeros(38)
        res = engine.predict_window(dummy_feat, tracking_quality=1.0)

        self.assertEqual(res["status"], "PREDICTING")
        self.assertIn(res["predicted_class_name"], CLASS_NAMES)
        self.assertEqual(len(res["probabilities"]), 3)

    def test_input_dimension_validation(self):
        """Verify that invalid feature lengths raise ValueError."""
        engine = ModelInferenceEngine(model_type="random_forest")
        with self.assertRaises(ValueError):
            engine.predict_window(np.ones(25))
        with self.assertRaises(ValueError):
            engine.predict_window(np.ones(50))

    def test_nan_and_inf_sanitization(self):
        """Verify that NaNs and Infs do not crash inference."""
        engine = ModelInferenceEngine(model_type="random_forest")
        dirty_feat = np.ones(38)
        dirty_feat[5] = np.nan
        dirty_feat[12] = np.inf
        dirty_feat[20] = -np.inf

        res = engine.predict_window(dirty_feat)
        self.assertEqual(res["status"], "PREDICTING")
        self.assertIn(res["predicted_class_name"], CLASS_NAMES)

    def test_warmup_status_reporting(self):
        """Verify warmup progress calculations."""
        engine = ModelInferenceEngine(model_type="random_forest", window_duration=30.0)
        w1 = engine.get_warmup_status(15.0)
        self.assertEqual(w1["status"], "ML_WARMING_UP")
        self.assertEqual(w1["progress"], 0.5)
        self.assertEqual(w1["elapsed_seconds"], 15.0)
        self.assertEqual(w1["target_seconds"], 30.0)

        w2 = engine.get_warmup_status(35.0)
        self.assertEqual(w2["progress"], 1.0)


class TestDriverMonitorLiveIntegration(unittest.TestCase):
    def test_driver_monitor_auto_init_ml(self):
        """Verify DriverMonitor automatically initializes ModelInferenceEngine."""
        monitor = DriverMonitor(calibration_seconds=1.0, auto_init_ml=True)
        self.assertIsNotNone(monitor.inference_engine)
        self.assertIsNotNone(monitor.feature_aggregator)
        monitor.close()

    def test_warmup_vs_predicting_state_separation(self):
        """Verify distinct heuristic and ML fields in monitor status."""
        monitor = DriverMonitor(calibration_seconds=0.5, auto_init_ml=True)

        # Blank frame
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        _, status = monitor.process(blank)

        self.assertEqual(status["heuristic_status"], "FACE_NOT_DETECTED")
        self.assertEqual(status["ml_status"], "ML_WARMING_UP")
        self.assertIsNone(status["ml_prediction"])
        self.assertIn("ml_readiness", status)
        self.assertIn("tracking_quality", status)
        monitor.close()

    def test_visual_overlays_rendering(self):
        """Verify visual drawing works on frames with different overlay modes."""
        for mode in ["mesh_and_axes", "full_mesh", "key_landmarks", "eye_emphasis", "minimal"]:
            monitor = DriverMonitor(overlay_mode=mode, show_hud=True)
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            ann, status = monitor.process(blank)
            self.assertIsNotNone(ann)
            self.assertEqual(ann.shape, (480, 640, 3))
            monitor.close()


if __name__ == "__main__":
    unittest.main()
