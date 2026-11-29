"""Phase 4 Research & Production ML Package (ml.v4).

Contains:
  - features_v3: Causal, wrap-invariant 115D feature engineering with exact batch/streaming parity.
  - pmtff_v3: Fixed & regularized PMTFF v3 neural model + PRTF-Hybrid calibrated ensemble.
  - evaluation_v4: Clustered bootstrap CIs, Wilcoxon + Holm-Bonferroni tests, Brier/ECE calibration.
"""

from ml.v4.features_v3 import (
    RAW_FEATURE_COLS,
    OCULAR_STREAM_COLS,
    ORAL_STREAM_COLS,
    HEAD_POSE_STREAM_COLS,
    JOINT_FEATURE_COLS_V3,
    CausalFeatureEngineerV3,
)
from ml.v4.pmtff_v3 import (
    PMTFFv3Model,
    PRTFHybridClassifier,
    TemperatureCalibrator,
)

__all__ = [
    "RAW_FEATURE_COLS",
    "OCULAR_STREAM_COLS",
    "ORAL_STREAM_COLS",
    "HEAD_POSE_STREAM_COLS",
    "JOINT_FEATURE_COLS_V3",
    "CausalFeatureEngineerV3",
    "PMTFFv3Model",
    "PRTFHybridClassifier",
    "TemperatureCalibrator",
]
