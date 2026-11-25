"""Unified Model Inference Engine for DrowsyAlert AI.

Provides a clean, modular runtime inference contract for real-time video streaming:
  - Supported models:
      1. Random Forest Baseline (B0, 3-class): models/v3_fold1_fold2_baselines/random_forest.pkl
      2. PMTFF v2 Neural Architecture (Mode 1, 3-class): models/pmtff_v2/pmtff_v2_mode1.npz
  - Handles dictionary-wrapped pickle artifacts, RobustScaler transformations,
    38-feature schema validation, and multi-scale temporal dynamics.
  - Distinguishes warming-up states (pre-30s) from validated active predictions.
"""

import os
import sys
import json
import time
import pickle
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List, Union

import numpy as np

# Ensure project root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.pmtff_v2.dynamics import FEATURE_COLS
from ml.pmtff_v2.model import PMTFFv2Model
from ml.pmtff_v2.normalizer import CohortRobustNormalizer
from ml.pmtff_v2.dynamics import MultiScaleDynamicsExtractor

DEFAULT_RF_PATH = REPO_ROOT / "models" / "v3_fold1_fold2_baselines" / "random_forest.pkl"
DEFAULT_PMTFF_PATH = REPO_ROOT / "models" / "pmtff_v2" / "pmtff_v2_mode1.npz"
DEFAULT_COHORT_PATH = REPO_ROOT / "models" / "pmtff_v2" / "cohort_normalizer.json"

CLASS_NAMES = ["Alert", "Low Vigilance", "Drowsy"]


class ModelInferenceEngine:
    """Manages model loading, input transformation, and streaming window inference."""

    def __init__(
        self,
        model_type: str = "random_forest",
        model_path: Optional[Union[str, Path]] = None,
        cohort_normalizer_path: Optional[Union[str, Path]] = None,
        window_duration: float = 30.0,
    ):
        self.model_type = model_type.lower()
        self.window_duration = float(window_duration)
        self.model_name = "Uninitialized"
        self.model: Any = None
        self.scaler: Any = None
        self.feature_cols: List[str] = list(FEATURE_COLS)
        self.dynamics_extractor: Optional[MultiScaleDynamicsExtractor] = None
        self.is_loaded = False
        self.latest_prediction: Optional[Dict[str, Any]] = None

        if self.model_type in ("random_forest", "rf", "baseline"):
            path = model_path or DEFAULT_RF_PATH
            self._load_random_forest(path)
        elif self.model_type in ("pmtff_v2", "pmtff"):
            m_path = model_path or DEFAULT_PMTFF_PATH
            c_path = cohort_normalizer_path or DEFAULT_COHORT_PATH
            self._load_pmtff_v2(m_path, c_path)
        else:
            raise ValueError(f"Unsupported model type: {model_type}. Expected 'random_forest' or 'pmtff_v2'.")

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
            # Fallback if raw estimator
            self.model = pkg
            self.scaler = None
            self.model_name = "Random Forest (Raw Estimator)"

        # Validate feature count
        if hasattr(self.model, "n_features_in_") and self.model.n_features_in_ != len(FEATURE_COLS):
            raise ValueError(
                f"Feature count mismatch: model expects {self.model.n_features_in_}, "
                f"FEATURE_COLS defines {len(FEATURE_COLS)}"
            )

        self.model_type = "random_forest"
        self.is_loaded = True

    def _load_pmtff_v2(self, model_path: Union[str, Path], normalizer_path: Union[str, Path]):
        """Load PMTFF v2 neural architecture and cohort normalizer."""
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
        self.model_name = "PMTFF v2 (Personalised Multi-Scale Fusion)"
        self.model_type = "pmtff_v2"
        self.is_loaded = True

    def predict_window(
        self,
        features: Union[np.ndarray, List[float]],
        tracking_quality: float = 1.0,
    ) -> Dict[str, Any]:
        """Execute inference on an aggregated 30-second feature vector.

        Args:
            features: 38-dimensional numerical feature vector.
            tracking_quality: Proportion of valid tracking frames in window (0.0 to 1.0).

        Returns:
            Dictionary with prediction details, probabilities, and confidence.
        """
        if not self.is_loaded:
            raise RuntimeError("ModelInferenceEngine is not loaded.")

        feat_arr = np.asarray(features, dtype=np.float64).ravel()
        if len(feat_arr) != len(FEATURE_COLS):
            raise ValueError(f"Expected {len(FEATURE_COLS)} features, got {len(feat_arr)}")

        # Ensure finite values
        feat_clean = np.nan_to_num(feat_arr, nan=0.0, posinf=0.0, neginf=0.0).reshape(1, -1)

        if self.model_type == "random_forest":
            if self.scaler is not None:
                X_scaled = self.scaler.transform(feat_clean)
            else:
                X_scaled = feat_clean

            probs = self.model.predict_proba(X_scaled)[0]
            pred_idx = int(np.argmax(probs))

        elif self.model_type == "pmtff_v2":
            X_norm = self.scaler.transform(feat_clean)
            dyn_dict = self.dynamics_extractor.process_sequence(X_norm)
            probs = self.model.predict_proba(dyn_dict)[0]
            pred_idx = int(np.argmax(probs))

        else:
            raise RuntimeError(f"Unknown model type: {self.model_type}")

        # Ensure 3-class probabilities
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
            "tracking_quality": round(float(tracking_quality), 4),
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
