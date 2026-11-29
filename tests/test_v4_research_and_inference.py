"""Automated Phase 4 Test Suite: Causal V3 Features, PMTFF v3 Gradients,
Live-vs-Offline Equivalence, Inference Engine, and Artifact Verification.
"""

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from detector import DriverMonitor
from ml.inference_engine import CLASS_NAMES, ModelInferenceEngine
from ml.pmtff_v2.streaming import StreamingFeatureAggregator
from ml.v4.features_v3 import JOINT_FEATURE_COLS_V3, RAW_FEATURE_COLS, CausalFeatureEngineerV3
from ml.v4.pmtff_v3 import PMTFFv3Model, PRTFHybridClassifier


class TestCausalFeatureEngineerV3(unittest.TestCase):
    def test_batch_vs_streaming_exact_equivalence(self):
        rng = np.random.RandomState(42)
        X38 = rng.uniform(0.0, 1.0, size=(25, 38))
        X38[:, 0] = 0.98
        X38[:, 1] = 0.02

        fe_batch = CausalFeatureEngineerV3(ema_alpha=0.30)
        batch_out = fe_batch.transform_sequence(X38)

        fe_stream = CausalFeatureEngineerV3(ema_alpha=0.30)
        stream_rows = [fe_stream.transform_step(X38[i]) for i in range(len(X38))]

        for key in ("z_oc", "z_or", "z_hp", "r", "z_joint"):
            stream_mat = np.vstack([row[key] for row in stream_rows])
            np.testing.assert_allclose(batch_out[key], stream_mat, atol=1e-12)

    def test_strict_causality_and_boundary_reset(self):
        rng = np.random.RandomState(7)
        X_a = rng.randn(10, 38)
        X_a[:, 0] = 1.0
        X_b = X_a.copy()
        X_b[5:, :] += 50.0  # Alter future windows

        fe = CausalFeatureEngineerV3()
        out_a = fe.transform_sequence(X_a)["z_joint"]
        out_b = fe.transform_sequence(X_b)["z_joint"]

        # Windows 0..4 must be bit-for-bit identical despite future changes
        np.testing.assert_allclose(out_a[:5], out_b[:5], atol=1e-12)

        # Video boundary isolation in DataFrame
        df = pd.DataFrame(X_a, columns=RAW_FEATURE_COLS)
        df["video_id"] = ["vid1"] * 5 + ["vid2"] * 5
        out_df = fe.transform_dataframe(df)["z_joint"]
        out_vid2_alone = fe.transform_sequence(X_a[5:])["z_joint"]
        np.testing.assert_allclose(out_df[5:], out_vid2_alone, atol=1e-12)


class TestPMTFFv3Model(unittest.TestCase):
    def test_analytical_gradients_match_finite_difference(self):
        rng = np.random.RandomState(123)
        N = 6
        model = PMTFFv3Model(
            d_oc=10, d_or=6, d_hp=8, d_e=6, d_head=6,
            dropout_p=0.0, weight_decay=0.0, label_smoothing=0.0, random_state=123,
        )
        z_oc = rng.randn(N, 10)
        z_or = rng.randn(N, 6)
        z_hp = rng.randn(N, 8)
        rho = rng.uniform(0.6, 1.0, size=(N, 1))
        r = np.hstack([rho, 1.0 - rho, np.log1p(rho)])
        y_oh = np.eye(3)[rng.randint(0, 3, size=N)]

        probs, cache = model._forward(z_oc, z_or, z_hp, r, is_training=False)
        dlogits = (probs - y_oh) / N
        grads = model._backward(dlogits, cache)

        def loss_fn():
            p, _ = model._forward(z_oc, z_or, z_hp, r, is_training=False)
            return -np.sum(y_oh * np.log(np.clip(p, 1e-12, 1.0))) / N

        eps = 1e-6
        params = model._get_trainable_params()
        for name, param in params.items():
            flat_p = param.ravel()
            flat_g = grads[name].ravel()
            for idx in range(min(5, len(flat_p))):
                orig = flat_p[idx]
                flat_p[idx] = orig + eps
                lp = loss_fn()
                flat_p[idx] = orig - eps
                lm = loss_fn()
                flat_p[idx] = orig
                num_g = (lp - lm) / (2 * eps)
                self.assertAlmostEqual(
                    float(flat_g[idx]), float(num_g), places=5,
                    msg=f"Gradient mismatch on {name}[{idx}]: analytical={flat_g[idx]}, num={num_g}"
                )

    def test_non_collapsed_gates_with_perfect_tracking(self):
        model = PMTFFv3Model(random_state=42)
        N = 8
        rng = np.random.RandomState(0)
        d = {
            "z_oc": rng.randn(N, 65),
            "z_or": rng.randn(N, 18),
            "z_hp": rng.randn(N, 31),
            "r": np.hstack([np.ones((N, 1)), np.zeros((N, 1)), np.full((N, 1), np.log1p(1.0))]),
        }
        probs, eff_gates = model.predict_with_gates(d)
        self.assertGreater(np.max(eff_gates), 0.1)
        self.assertGreater(len(np.unique(np.round(probs, 5), axis=0)), 1)


class TestInferenceEngineV4AndEquivalence(unittest.TestCase):
    def test_v4_causal_rf_loading_abstention_and_latency(self):
        engine = ModelInferenceEngine(model_type="causal_rf_v4")
        self.assertTrue(engine.is_loaded)
        self.assertEqual(engine.model_type, "causal_rf_v4")

        # 1. Valid tracking prediction
        x = np.zeros(38, dtype=np.float64)
        x[0] = 0.99
        x[1] = 0.01
        x[8:14] = 0.27  # ear stats
        res = engine.predict_window(x, tracking_quality=0.99)
        self.assertEqual(res["status"], "PREDICTING")
        self.assertIn(res["predicted_class_name"], CLASS_NAMES)
        self.assertAlmostEqual(sum(res["probabilities"].values()), 1.0, places=3)

        # 2. Poor tracking must return UNABLE_TO_ASSESS
        res_bad = engine.predict_window(x, tracking_quality=0.20)
        self.assertEqual(res_bad["status"], "UNABLE_TO_ASSESS")
        self.assertIsNone(res_bad["predicted_class_idx"])
        self.assertIsNone(res_bad["probabilities"])

        # 3. Session reset determinism
        engine.reset_session()
        res_reset = engine.predict_window(x, tracking_quality=0.99)
        self.assertEqual(res_reset["probabilities"], res["probabilities"])

        # 4. CPU latency check (< 50 ms per 30s window on single thread)
        t0 = time.perf_counter()
        for _ in range(50):
            engine.predict_window(x, tracking_quality=0.99)
        mean_ms = ((time.perf_counter() - t0) * 1000.0) / 50.0
        self.assertLess(mean_ms, 50.0, f"Single-window CPU latency too high: {mean_ms:.2f} ms")

    def test_pmtff_v3_loading_and_prediction(self):
        engine = ModelInferenceEngine(model_type="pmtff_v3")
        self.assertTrue(engine.is_loaded)
        x = np.ones(38, dtype=np.float64) * 0.2
        x[0] = 1.0
        x[1] = 0.0
        res = engine.predict_window(x, tracking_quality=1.0)
        self.assertEqual(res["status"], "PREDICTING")
        self.assertIn(res["predicted_class_name"], CLASS_NAMES)

    def test_streaming_aggregator_matches_offline_sway_and_nodding(self):
        agg = StreamingFeatureAggregator(window_duration=30.0)
        pitches = [-170.0] * 20
        pitches[5] = -190.0  # diff = -20 < -15 -> 1 nodding event
        yaws = [5.0 + 0.5 * i for i in range(20)]
        rolls = [-10.0] * 20

        # Feed frames at 1 Hz over 30s
        feat = None
        for i in range(31):
            idx = min(i, 19)
            out = agg.add_frame(
                timestamp=float(i), ear=0.28, mar=0.005,
                pitch=pitches[idx], yaw=yaws[idx], roll=rolls[idx], face_detected=True,
            )
            if out is not None:
                feat = out

        self.assertIsNotNone(feat)
        nod_idx = RAW_FEATURE_COLS.index("nodding_events")
        sway_idx = RAW_FEATURE_COLS.index("head_sway_metric")
        self.assertEqual(feat[nod_idx], 1.0)
        self.assertGreater(feat[sway_idx], 0.0)

    def test_driver_monitor_defaults_to_v4_and_releases(self):
        with DriverMonitor(calibration_seconds=0.5, auto_init_ml=True) as mon:
            self.assertIsNotNone(mon.inference_engine)
            self.assertEqual(mon.inference_engine.model_type, "causal_rf_v4")

    def test_v4_research_artifacts_present_and_valid(self):
        exp_dir = REPO_ROOT / "experiments" / "v4_phase4_research"
        summary_path = exp_dir / "results_summary_v4.json"
        oof_path = exp_dir / "oof_predictions" / "all_models_oof.csv"
        if not summary_path.exists() or not oof_path.exists():
            self.skipTest("Offline research artifacts (experiments/) not present in this checkout.")
        self.assertTrue(summary_path.exists())
        self.assertTrue(oof_path.exists())
        with open(summary_path, "r") as f:
            data = json.load(f)
        self.assertIn("B0_RF_Baseline_38D", data["results"])
        self.assertIn("B3_CausalDyn_RF_115D_Stab", data["results"])
        self.assertGreater(
            data["results"]["B3_CausalDyn_RF_115D_Stab"]["window_metrics"]["macro_f1"],
            data["results"]["B0_RF_Baseline_38D"]["window_metrics"]["macro_f1"],
        )


if __name__ == "__main__":
    unittest.main()
