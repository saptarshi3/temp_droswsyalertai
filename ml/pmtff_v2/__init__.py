"""PMTFF v2: Personalised Multi-Scale Temporal Feature Fusion (Version 2.0).

A lightweight, scientifically grounded driver drowsiness classification architecture
specifically designed for small-to-medium participant cohorts (e.g. UTA-RLDD).

Modules:
    - normalizer: CohortRobustNormalizer (Mode 1) & AlertCalibratedNormalizer (Mode 2)
    - dynamics: MultiScaleDynamicsExtractor (short, medium, long scales with boundary flags)
    - model: PMTFFv2Model (encoders, reliability gating, bottleneck MLP, loss)
    - stabilizer: TemporalStabilizer (causal exponential smoothing & state hysteresis)
    - streaming: StreamingFeatureAggregator (real-time frame-to-window feature aggregation)
"""

from ml.pmtff_v2.normalizer import CohortRobustNormalizer, AlertCalibratedNormalizer
from ml.pmtff_v2.dynamics import MultiScaleDynamicsExtractor, MODALITY_INDICES, FEATURE_COLS
from ml.pmtff_v2.model import PMTFFv2Model
from ml.pmtff_v2.stabilizer import TemporalStabilizer
from ml.pmtff_v2.streaming import StreamingFeatureAggregator

__all__ = [
    "CohortRobustNormalizer",
    "AlertCalibratedNormalizer",
    "MultiScaleDynamicsExtractor",
    "PMTFFv2Model",
    "TemporalStabilizer",
    "StreamingFeatureAggregator",
    "MODALITY_INDICES",
    "FEATURE_COLS",
]
