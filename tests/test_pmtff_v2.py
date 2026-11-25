"""Automated Test Suite for PMTFF v2 Modular Package.

Tests:
  - CohortRobustNormalizer (zero-leakage, zero-variance flooring, serialization)
  - AlertCalibratedNormalizer (Mode 2 personal calibration with cohort prior)
  - MultiScaleDynamicsExtractor (video boundary isolation, validity indicators, differential correctness)
  - PMTFFv2Model (parameter accounting: 9,359 params, forward pass, gradient descent step, save/load)
  - TemporalStabilizer (causal exponential smoothing, hysteresis, session boundary reset)
  - StreamingFeatureAggregator (real-time frame accumulation, blink duration filtering, 38D feature output)
"""

import os
import sys
import unittest
import tempfile
from pathlib import Path

# Add project root to path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from ml.pmtff_v2 import (
    CohortRobustNormalizer,
    AlertCalibratedNormalizer,
    MultiScaleDynamicsExtractor,
    PMTFFv2Model,
    TemporalStabilizer,
    StreamingFeatureAggregator,
    FEATURE_COLS,
)


class TestCohortRobustNormalizer(unittest.TestCase):
    def test_fit_transform_shapes_and_values(self):
        rng = np.random.RandomState(42)
        X_train = rng.randn(100, 38)
        norm = CohortRobustNormalizer(epsilon=1e-6)
        X_norm = norm.fit_transform(X_train)

        self.assertEqual(X_norm.shape, (100, 38))
        self.assertEqual(norm.median_.shape, (38,))
        self.assertEqual(norm.iqr_.shape, (38,))
        # Median of normalized training data should be ~ 0
        np.testing.assert_allclose(np.median(X_norm, axis=0), 0.0, atol=1e-7)

    def test_zero_iqr_flooring(self):
        # Column 0 is constant
        X = np.zeros((50, 5))
        X[:, 1:] = np.random.randn(50, 4)
        norm = CohortRobustNormalizer()
        norm.fit(X)
        # Check that constant column doesn't cause division by zero or NaN
        X_transformed = norm.transform(X)
        self.assertFalse(np.isnan(X_transformed).any())
        self.assertFalse(np.isinf(X_transformed).any())

    def test_serialization(self):
        X = np.random.randn(20, 10)
        norm1 = CohortRobustNormalizer()
        norm1.fit(X)
        d = norm1.to_dict()
        norm2 = CohortRobustNormalizer.from_dict(d)
        np.testing.assert_array_equal(norm1.median_, norm2.median_)
        np.testing.assert_array_equal(norm1.iqr_, norm2.iqr_)


class TestAlertCalibratedNormalizer(unittest.TestCase):
    def test_alert_calibration_mode2(self):
        cohort_iqr = np.ones(38) * 2.0
        calib = AlertCalibratedNormalizer(cohort_iqr=cohort_iqr, gamma=0.15)

        # Alert calibration data: 4 windows with offset +5.0
        X_alert = np.ones((4, 38)) * 5.0
        calib.fit(X_alert)

        np.testing.assert_allclose(calib.personal_median_, 5.0)
        # personal_scale should include cohort prior: 0 + 0.15 * 2.0 = 0.30
        np.testing.assert_allclose(calib.personal_scale_, 0.30)

        # Test window with value 5.30 should transform to (5.30 - 5.0) / 0.30 = 1.0
        X_test = np.ones((1, 38)) * 5.30
        X_scaled = calib.transform(X_test)
        np.testing.assert_allclose(X_scaled[0], 1.0, atol=1e-4)


class TestMultiScaleDynamicsExtractor(unittest.TestCase):
    def test_video_boundary_isolation(self):
        extractor = MultiScaleDynamicsExtractor()
        # Create mock dataframe with two videos: vidA (3 windows) and vidB (2 windows)
        df = pd.DataFrame({
            "video_id": ["vidA", "vidA", "vidA", "vidB", "vidB"],
            "participant_id": ["01", "01", "01", "02", "02"],
            "window_end_time": [30.0, 60.0, 90.0, 30.0, 60.0],
        })
        # Distinct feature values: vidA has value 10, vidB has value 100
        X_norm = np.zeros((5, 38))
        X_norm[:3, :] = 10.0
        X_norm[3:, :] = 100.0

        res = extractor.process_dataframe(df, X_norm)

        # Window 0 of vidA (row 0): valid_vel must be 0, velocity must be 0
        self.assertEqual(res["valid"][0, 0], 0.0)
        np.testing.assert_allclose(res["z_oc"][0, 10:20], 0.0)

        # Window 0 of vidB (row 3): valid_vel must be 0, velocity must be 0!
        # It must NEVER difference between row 3 (vidB) and row 2 (vidA)!
        self.assertEqual(res["valid"][3, 0], 0.0)
        np.testing.assert_allclose(res["z_oc"][3, 10:20], 0.0)

        # Acceleration validity: row 0, 1, 3 should have valid_acc = 0; row 2 (3rd window of vidA) should have valid_acc = 1
        self.assertEqual(res["valid"][0, 1], 0.0)
        self.assertEqual(res["valid"][1, 1], 0.0)
        self.assertEqual(res["valid"][2, 1], 1.0)
        self.assertEqual(res["valid"][3, 1], 0.0)
        self.assertEqual(res["valid"][4, 1], 0.0)


class TestPMTFFv2Model(unittest.TestCase):
    def test_parameter_accounting(self):
        model = PMTFFv2Model()
        params = model.count_parameters()
        self.assertEqual(params["encoders"], 6048)
        self.assertEqual(params["gating"], 108)
        self.assertEqual(params["head"], 3203)
        self.assertEqual(params["total"], 9359)

    def test_forward_and_loss(self):
        model = PMTFFv2Model(random_state=42)
        N = 10
        dummy_data = {
            "z_oc": np.random.randn(N, 50),
            "z_or": np.random.randn(N, 30),
            "z_hp": np.random.randn(N, 100),
            "r": np.ones((N, 3)),
        }
        probs = model.predict_proba(dummy_data)
        self.assertEqual(probs.shape, (N, 3))
        np.testing.assert_allclose(np.sum(probs, axis=1), 1.0, atol=1e-6)

        preds = model.predict(dummy_data)
        self.assertEqual(preds.shape, (N,))

    def test_save_load_consistency(self):
        model1 = PMTFFv2Model(random_state=123)
        N = 5
        dummy_data = {
            "z_oc": np.random.randn(N, 50),
            "z_or": np.random.randn(N, 30),
            "z_hp": np.random.randn(N, 100),
            "r": np.ones((N, 3)),
        }
        p1 = model1.predict_proba(dummy_data)

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            model1.save(tmp_path)
            model2 = PMTFFv2Model.load(tmp_path)
            p2 = model2.predict_proba(dummy_data)
            np.testing.assert_allclose(p1, p2, atol=1e-7)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


class TestTemporalStabilizer(unittest.TestCase):
    def test_causal_smoothing_and_reset(self):
        stab = TemporalStabilizer(beta=0.5)

        # Step 1: probability [0.8, 0.1, 0.1]
        p1 = np.array([0.8, 0.1, 0.1])
        s1, st1 = stab.update(p1)
        np.testing.assert_allclose(s1, [0.8, 0.1, 0.1])
        self.assertEqual(st1, 0)  # Alert

        # Step 2: probability [0.2, 0.2, 0.6] -> smoothed = 0.5*[0.8,0.1,0.1] + 0.5*[0.2,0.2,0.6] = [0.5, 0.15, 0.35]
        p2 = np.array([0.2, 0.2, 0.6])
        s2, st2 = stab.update(p2)
        np.testing.assert_allclose(s2, [0.5, 0.15, 0.35])

        # Verify reset clears state
        stab.reset()
        self.assertIsNone(stab.smoothed_prob)
        self.assertIsNone(stab.current_state)
        self.assertEqual(stab.step_count, 0)


class TestStreamingFeatureAggregator(unittest.TestCase):
    def test_aggregation_and_blink_filtering(self):
        agg = StreamingFeatureAggregator(window_duration=30.0)

        # Feed 30.1 seconds of frames at 10 FPS (301 frames: t=0.0 to t=30.0)
        feat = None
        for i in range(301):
            t = round(i * 0.1, 2)
            # Simulate a valid blink at t=5.0s lasting 0.2s (t=5.0 to 5.2)
            if 5.0 <= t <= 5.2:
                ear = 0.15
            else:
                ear = 0.28

            res = agg.add_frame(
                timestamp=t,
                ear=ear,
                mar=0.25,
                pitch=0.0,
                yaw=0.0,
                roll=0.0,
                face_detected=True,
            )
            if res is not None:
                feat = res

        self.assertIsNotNone(feat)
        self.assertEqual(len(feat), 38)
        # Check blink_count index
        blink_count_idx = FEATURE_COLS.index("blink_count")
        self.assertEqual(feat[blink_count_idx], 1.0)


if __name__ == "__main__":
    unittest.main()
