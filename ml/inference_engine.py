"""Unified Model Inference Engine for DrowsyAlert AI.

Provides a clean, modular runtime inference contract for real-time video streaming:
  - Supported models:
      1. Causal Multi-Scale RF V4 (Primary Phase 4, 3-class): models/v4_phase4/rf_causal_115d_v4.pkl
      2. PMTFF v3 Neural Architecture (Phase 4 Research, 3-class): models/v4_phase4/pmtff_v3_mode1.npz
      3. Random Forest Baseline (B0 Fallback, 3-class): models/v3_fold1_fold2_baselines/random_forest.pkl
      4. PMTFF v2 Legacy Neural (Mode 1, 3-class): models/pmtff_v2/pmtff_v2_mode1.npz
  - Enforces 38-feature raw schema validation, causal 115D temporal dynamics,
    causal temporal prediction stabilization, session boundary resets, and
    reliability abstention (UNABLE_TO_ASSESS when tracking_quality < min_tracking_quality).
"""

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.pmtff_v2.dynamics import FEATURE_COLS, MultiScaleDynamicsExtractor
from ml.pmtff_v2.model import PMTFFv2Model
from ml.pmtff_v2.normalizer import CohortRobustNormalizer
from ml.pmtff_v2.stabilizer import TemporalStabilizer
from ml.v4.features_v3 import CausalFeatureEngineerV3
from ml.v4.pmtff_v3 import PMTFFv3Model, PRTFHybridClassifier, TemperatureCalibrator

DEFAULT_V4_RF_PATH = REPO_ROOT / "models" / "v4_phase4" / "rf_causal_115d_v4.pkl"
DEFAULT_V4_PMTFF_PATH = REPO_ROOT / "models" / "v4_phase4" / "pmtff_v3_mode1.npz"
DEFAULT_V4_SCALERS_PATH = REPO_ROOT / "models" / "v4_phase4" / "pmtff_v3_scalers.pkl"
DEFAULT_RF_PATH = REPO_ROOT / "models" / "v3_fold1_fold2_baselines" / "random_forest.pkl"
DEFAULT_PMTFF_PATH = REPO_ROOT / "models" / "pmtff_v2" / "pmtff_v2_mode1.npz"
DEFAULT_COHORT_PATH = REPO_ROOT / "models" / "pmtff_v2" / "cohort_normalizer.json"

CLASS_NAMES = ["Alert", "Low Vigilance", "Drowsy"]


class ModelInferenceEngine:
    """Manages model loading, causal feature transformation, and streaming window inference."""

    def __init__(
        self,
        model_type: str = "causal_rf_v4",
        model_path: Optional[Union[str, Path]] = None,
        cohort_normalizer_path: Optional[Union[str, Path]] = None,
        window_duration: float = 30.0,
        min_tracking_quality: float = 0.50,
        use_stabilizer: bool = True,
    ):
        self.model_type = model_type.lower()
        self.window_duration = float(window_duration)
        self.min_tracking_quality = float(min_tracking_quality)
        self.use_stabilizer = bool(use_stabilizer)

        self.model_name = "Uninitialized"
        self.model: Any = None
        self.scaler: Any = None
        self.v3_scalers: Optional[Dict[str, Any]] = None
        self.feature_cols: List[str] = list(FEATURE_COLS)
        self.dynamics_extractor: Optional[MultiScaleDynamicsExtractor] = None
        self.feature_engineer_v3: Optional[CausalFeatureEngineerV3] = None
        self.stabilizer: Optional[TemporalStabilizer] = TemporalStabilizer(beta=0.45) if self.use_stabilizer else None
        self.is_loaded = False
        self.latest_prediction: Optional[Dict[str, Any]] = None

        if self.model_type in ("causal_rf_v4", "v4", "prtf_v4"):
            path = model_path or DEFAULT_V4_RF_PATH
            self._load_v4_causal_rf(path)
        elif self.model_type in ("pmtff_v3", "v3"):
            m_path = model_path or DEFAULT_V4_PMTFF_PATH
            s_path = cohort_normalizer_path or DEFAULT_V4_SCALERS_PATH
            self._load_pmtff_v3(m_path, s_path)
        elif self.model_type in ("random_forest", "rf", "baseline"):
            path = model_path or DEFAULT_RF_PATH
            self._load_random_forest(path)
        elif self.model_type in ("pmtff_v2", "pmtff"):
            m_path = model_path or DEFAULT_PMTFF_PATH
            c_path = cohort_normalizer_path or DEFAULT_COHORT_PATH
            self._load_pmtff_v2(m_path, c_path)
        else:
            raise ValueError(
                f"Unsupported model type: {model_type}. "
                "Expected 'causal_rf_v4', 'pmtff_v3', 'random_forest', or 'pmtff_v2'."
            )

    def _load_v4_causal_rf(self, path: Union[str, Path]):
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Phase 4 causal RF artifact not found at {p}")
        clf = PRTFHybridClassifier.load(p)
        if hasattr(clf.rf, "n_jobs"):
            clf.rf.n_jobs = 1
        if hasattr(clf.xgb, "n_jobs"):
            clf.xgb.n_jobs = 1
        self.model = clf
        self.scaler = clf.scaler
        self.feature_engineer_v3 = CausalFeatureEngineerV3(ema_alpha=0.30)
        self.model_name = "Causal Multi-Scale RF v4 (115D)"
        self.model_type = "causal_rf_v4"
        self.is_loaded = True

    def _load_pmtff_v3(self, model_path: Union[str, Path], scalers_path: Union[str, Path]):
        m_p = Path(model_path)
        s_p = Path(scalers_path)
        if not m_p.exists():
            raise FileNotFoundError(f"PMTFF v3 weights not found at {m_p}")
        if not s_p.exists():
            raise FileNotFoundError(f"PMTFF v3 scalers not found at {s_p}")

        self.model = PMTFFv3Model.load(m_p)
        with open(s_p, "rb") as f:
            self.v3_scalers = pickle.load(f)
        self.feature_engineer_v3 = CausalFeatureEngineerV3(ema_alpha=0.30)
        self.model_name = "PMTFF v3 (Causal Reliability-Gated Neural)"
        self.model_type = "pmtff_v3"
        self.is_loaded = True

    def _load_random_forest(self, path: Union[str, Path]):
        """Load and parse dictionary-wrapped Random Forest baseline artifact."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Random Forest model artifact not found at {p}")

        with open(p, "rb") as f:
            pkg = pickle.load(f)

        if isinstance(pkg, dict):
            if "model" not in pkg or "scaler" not in pkg:
                raise KeyError(f"Invalid model package in {p}. Keys found: {list(pkg.keys())}")
            self.model = pkg["model"]
            self.scaler = pkg["scaler"]
            self.feature_cols = pkg.get("feature_cols", list(FEATURE_COLS))
            self.model_name = f"Random Forest ({pkg.get('model_name', 'B0 Baseline')})"
        else:
            self.model = pkg
            self.scaler = None
            self.model_name = "Random Forest (Raw Estimator)"

        if hasattr(self.model, "n_jobs"):
            self.model.n_jobs = 1

        if hasattr(self.model, "n_features_in_") and self.model.n_features_in_ != len(FEATURE_COLS):
            raise ValueError(
                f"Feature count mismatch: model expects {self.model.n_features_in_}, "
                f"FEATURE_COLS defines {len(FEATURE_COLS)}"
            )

        self.model_type = "random_forest"
        self.is_loaded = True

    def _load_pmtff_v2(self, model_path: Union[str, Path], normalizer_path: Union[str, Path]):
        """Load legacy PMTFF v2 neural architecture and cohort normalizer."""
        m_p = Path(model_path)
        c_p = Path(normalizer_path)

        if not m_p.exists():
            raise FileNotFoundError(f"PMTFF v2 weights not found at {m_p}")
        if not c_p.exists():
            raise FileNotFoundError(f"Cohort normalizer not found at {c_p}")

        self.model = PMTFFv2Model.load(m_p)
        with open(c_p, "r") as f:
            norm_dict = json.load(f)
        self.scaler = CohortRobustNormalizer.from_dict(norm_dict)
        self.dynamics_extractor = MultiScaleDynamicsExtractor(default_tau=self.window_duration)
        self.model_name = "PMTFF v2 (Legacy Neural)"
        self.model_type = "pmtff_v2"
        self.is_loaded = True

    def reset_session(self):
        """Reset all causal temporal feature buffers and stabilizer state at session boundaries."""
        if self.feature_engineer_v3 is not None:
            self.feature_engineer_v3.reset()
        if self.stabilizer is not None:
            self.stabilizer.reset()
        self.latest_prediction = None

    def predict_window(
        self,
        features: Union[np.ndarray, List[float]],
        tracking_quality: float = 1.0,
    ) -> Dict[str, Any]:
        """Execute inference on an aggregated 30-second raw 38D feature vector."""
        if not self.is_loaded:
            raise RuntimeError("ModelInferenceEngine is not loaded.")

        feat_arr = np.asarray(features, dtype=np.float64).ravel()
        if len(feat_arr) != len(FEATURE_COLS):
            raise ValueError(f"Expected {len(FEATURE_COLS)} features, got {len(feat_arr)}")

        q = float(np.clip(tracking_quality, 0.0, 1.0))
        if q < self.min_tracking_quality:
            result = {
                "status": "UNABLE_TO_ASSESS",
                "model_name": self.model_name,
                "predicted_class_idx": None,
                "predicted_class_name": "Unable to Assess",
                "probabilities": None,
                "confidence": 0.0,
                "timestamp": time.time(),
                "tracking_quality": round(q, 4),
                "message": (
                    f"Tracking quality ({q * 100:.1f}%) below minimum threshold "
                    f"({self.min_tracking_quality * 100:.0f}%)."
                ),
            }
            self.latest_prediction = result
            return result

        feat_clean = np.nan_to_num(feat_arr, nan=0.0, posinf=0.0, neginf=0.0)

        if self.model_type == "causal_rf_v4":
            step_dict = self.feature_engineer_v3.transform_step(feat_clean)
            raw_probs = self.model.predict_proba(step_dict["z_joint"], apply_calibration=False)[0]
            if self.stabilizer is not None:
                probs, pred_idx = self.stabilizer.update(raw_probs)
            else:
                probs = raw_probs
                pred_idx = int(np.argmax(probs))

        elif self.model_type == "pmtff_v3":
            step_dict = self.feature_engineer_v3.transform_step(feat_clean)
            streams = {
                "z_oc": np.clip(self.v3_scalers["sc_oc"].transform(step_dict["z_oc"]), -10.0, 10.0),
                "z_or": np.clip(self.v3_scalers["sc_or"].transform(step_dict["z_or"]), -10.0, 10.0),
                "z_hp": np.clip(self.v3_scalers["sc_hp"].transform(step_dict["z_hp"]), -10.0, 10.0),
                "r": step_dict["r"],
            }
            raw_probs = self.model.predict_proba(streams)[0]
            if self.stabilizer is not None:
                probs, pred_idx = self.stabilizer.update(raw_probs)
            else:
                probs = raw_probs
                pred_idx = int(np.argmax(probs))

        elif self.model_type == "random_forest":
            feat_2d = feat_clean.reshape(1, -1)
            X_scaled = self.scaler.transform(feat_2d) if self.scaler is not None else feat_2d
            probs = self.model.predict_proba(X_scaled)[0]
            pred_idx = int(np.argmax(probs))

        elif self.model_type == "pmtff_v2":
            X_norm = self.scaler.transform(feat_clean.reshape(1, -1))
            dyn_dict = self.dynamics_extractor.process_sequence(X_norm)
            probs = self.model.predict_proba(dyn_dict)[0]
            pred_idx = int(np.argmax(probs))

        else:
            raise RuntimeError(f"Unknown model type: {self.model_type}")

        if len(probs) != 3:
            full_probs = np.zeros(3)
            full_probs[:len(probs)] = probs
            probs = full_probs

        class_name = CLASS_NAMES[pred_idx] if 0 <= pred_idx < len(CLASS_NAMES) else "Unknown"
        confidence = float(probs[pred_idx])

        result = {
            "status": "PREDICTING",
            "model_name": self.model_name,
            "predicted_class_idx": pred_idx,
            "predicted_class_name": class_name,
            "probabilities": {
                CLASS_NAMES[0]: round(float(probs[0]), 4),
                CLASS_NAMES[1]: round(float(probs[1]), 4),
                CLASS_NAMES[2]: round(float(probs[2]), 4),
            },
            "confidence": round(confidence, 4),
            "timestamp": time.time(),
            "tracking_quality": round(q, 4),
        }
        self.latest_prediction = result
        return result

    def get_warmup_status(self, elapsed_seconds: float) -> Dict[str, Any]:
        """Return standardized status when window is still accumulating."""
        target = self.window_duration
        progress = min(1.0, max(0.0, elapsed_seconds / target))
        return {
            "status": "ML_WARMING_UP",
            "model_name": self.model_name,
            "progress": round(progress, 3),
            "elapsed_seconds": round(elapsed_seconds, 1),
            "target_seconds": round(target, 1),
            "message": f"Accumulating 30s window ({elapsed_seconds:.1f}s / {target:.1f}s, {int(progress * 100)}%)",
        }
