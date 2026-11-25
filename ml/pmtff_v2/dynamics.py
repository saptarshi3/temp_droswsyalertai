"""Multi-Scale Temporal Dynamics Extractor for PMTFF v2.

Formulates causal, timestamp-aware temporal dynamics across three operational scales:
  1. Short-Scale Velocity (dx/dt, 30s window-to-window transition)
  2. Acceleration (d^2x/dt^2, second-order rate of change)
  3. Medium-Scale Moving Trend (~60s rolling delta)
  4. Long-Scale Cumulative Drift (~120s+ cumulative fatigue sag)

CRITICAL SAFETY GUARANTEES:
  - Video Boundary Isolation: Differencing is strictly grouped by video_id.
    Never differences across videos or participants.
  - Boundary Validity Flags: Emits explicit binary flags (valid_vel, valid_acc)
    so boundary zeros are not conflated with stationary driver physiology.
"""

from typing import Dict, List, Tuple, Optional, Union
import numpy as np
import pandas as pd

FEATURE_COLS = [
    "face_detection_ratio", "missing_feature_ratio",
    "blink_count", "blink_rate_per_min", "mean_blink_duration",
    "perclos", "nodding_events", "head_sway_metric",
    "ear_mean", "ear_std", "ear_min", "ear_max", "ear_p10", "ear_p90",
    "mar_mean", "mar_std", "mar_min", "mar_max", "mar_p10", "mar_p90",
    "pitch_mean", "pitch_std", "pitch_min", "pitch_max", "pitch_p10", "pitch_p90",
    "yaw_mean", "yaw_std", "yaw_min", "yaw_max", "yaw_p10", "yaw_p90",
    "roll_mean", "roll_std", "roll_min", "roll_max", "roll_p10", "roll_p90"
]

# Modality Index Partitioning
# 1. Tracking: 2 features
TRACKING_COLS = ["face_detection_ratio", "missing_feature_ratio"]

# 2. Ocular: 10 features
OCULAR_COLS = [
    "ear_mean", "ear_std", "ear_min", "ear_max", "ear_p10", "ear_p90",
    "perclos", "blink_rate_per_min", "mean_blink_duration", "blink_count"
]

# 3. Oral: 6 features
ORAL_COLS = [
    "mar_mean", "mar_std", "mar_min", "mar_max", "mar_p10", "mar_p90"
]

# 4. Head-Pose: 20 features
HEAD_POSE_COLS = [
    "pitch_mean", "pitch_std", "pitch_min", "pitch_max", "pitch_p10", "pitch_p90",
    "yaw_mean", "yaw_std", "yaw_min", "yaw_max", "yaw_p10", "yaw_p90",
    "roll_mean", "roll_std", "roll_min", "roll_max", "roll_p10", "roll_p90",
    "nodding_events", "head_sway_metric"
]

MODALITY_INDICES = {
    "tracking": [FEATURE_COLS.index(c) for c in TRACKING_COLS],
    "ocular": [FEATURE_COLS.index(c) for c in OCULAR_COLS],
    "oral": [FEATURE_COLS.index(c) for c in ORAL_COLS],
    "head_pose": [FEATURE_COLS.index(c) for c in HEAD_POSE_COLS],
}


class MultiScaleDynamicsExtractor:
    """Extracts causal multi-scale differential representations from window feature sequences."""

    def __init__(self, default_tau: float = 30.0):
        self.default_tau = float(default_tau)
        self.tracking_idx = np.array(MODALITY_INDICES["tracking"])
        self.ocular_idx = np.array(MODALITY_INDICES["ocular"])
        self.oral_idx = np.array(MODALITY_INDICES["oral"])
        self.head_pose_idx = np.array(MODALITY_INDICES["head_pose"])

    def process_sequence(
        self,
        X_norm: np.ndarray,
        timestamps: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Extract multi-scale dynamics for a single video sequence (sorted chronologically).

        Args:
            X_norm: (N, 38) normalized window features for one video.
            timestamps: (N,) window center timestamps (seconds). If None, inferred via tau * (i + 0.5).

        Returns:
            Dictionary containing:
              - 'z_oc': (N, 50) Ocular dynamic stream [raw, vel, med, long, acc]
              - 'z_or': (N, 30) Oral dynamic stream [raw, vel, med, long, acc]
              - 'z_hp': (N, 100) Head-pose dynamic stream [raw, vel, med, long, acc]
              - 'r': (N, 3) Tracking reliability vector [rho, eta, log(1 + rho)]
              - 'valid': (N, 2) Boundary validity indicators [valid_vel, valid_acc]
              - 'z_fused_flat': (N, 185) Complete concatenated feature vector
        """
        N = X_norm.shape[0]
        if timestamps is None or len(timestamps) != N:
            timestamps = np.arange(N, dtype=np.float64) * self.default_tau + (self.default_tau * 0.5)
        else:
            timestamps = np.asarray(timestamps, dtype=np.float64)

        # Preallocate differentials for all 38 features
        vel = np.zeros_like(X_norm)
        acc = np.zeros_like(X_norm)
        med_trend = np.zeros_like(X_norm)
        long_drift = np.zeros_like(X_norm)

        valid_vel = np.zeros((N, 1), dtype=np.float64)
        valid_acc = np.zeros((N, 1), dtype=np.float64)

        for i in range(N):
            # 1. Short-Scale Velocity (dx/dt)
            if i >= 1:
                dt_vel = max(timestamps[i] - timestamps[i - 1], 1e-3)
                vel[i] = (X_norm[i] - X_norm[i - 1]) / dt_vel
                valid_vel[i] = 1.0

            # 2. Acceleration (d^2x/dt^2)
            if i >= 2:
                dt_acc = max(timestamps[i] - timestamps[i - 2], 1e-3)
                acc[i] = 2.0 * (vel[i] - vel[i - 1]) / dt_acc
                valid_acc[i] = 1.0

            # 3. Medium-Scale Moving Trend (~60s rolling delta)
            if i >= 1:
                k_med = min(2, i)
                med_trend[i] = X_norm[i] - np.mean(X_norm[i - k_med:i], axis=0)

            # 4. Long-Scale Cumulative Drift (~120s+ cumulative sag)
            if i >= 1:
                k_long = min(4, i)
                long_drift[i] = X_norm[i] - np.mean(X_norm[i - k_long:i], axis=0)

        # Modality Partitioning
        def build_modality_stream(indices: np.ndarray) -> np.ndarray:
            return np.hstack([
                X_norm[:, indices],
                vel[:, indices],
                med_trend[:, indices],
                long_drift[:, indices],
                acc[:, indices],
            ])

        z_oc = build_modality_stream(self.ocular_idx)     # 10 * 5 = 50
        z_or = build_modality_stream(self.oral_idx)       # 6 * 5 = 30
        z_hp = build_modality_stream(self.head_pose_idx)  # 20 * 5 = 100

        # Tracking Reliability
        rho = X_norm[:, self.tracking_idx[0]: self.tracking_idx[0] + 1]
        # In case missing_feature_ratio is index 1
        eta = X_norm[:, self.tracking_idx[1]: self.tracking_idx[1] + 1]
        log_rho = np.log1p(np.clip(rho, 0.0, 1.0))
        r = np.hstack([rho, eta, log_rho])  # 3 features

        valid = np.hstack([valid_vel, valid_acc])  # 2 features

        z_fused_flat = np.hstack([z_oc, z_or, z_hp, r, valid])  # 50 + 30 + 100 + 3 + 2 = 185

        return {
            "z_oc": z_oc,
            "z_or": z_or,
            "z_hp": z_hp,
            "r": r,
            "valid": valid,
            "z_fused_flat": z_fused_flat,
        }

    def process_dataframe(
        self,
        df: pd.DataFrame,
        X_norm: np.ndarray,
        video_col: str = "video_id",
        time_col: str = "window_end_time",
    ) -> Dict[str, np.ndarray]:
        """Process full dataset grouped by video to prevent cross-video boundary leakage."""
        N_total = len(df)
        z_oc_all = np.zeros((N_total, 50), dtype=np.float64)
        z_or_all = np.zeros((N_total, 30), dtype=np.float64)
        z_hp_all = np.zeros((N_total, 100), dtype=np.float64)
        r_all = np.zeros((N_total, 3), dtype=np.float64)
        valid_all = np.zeros((N_total, 2), dtype=np.float64)
        z_fused_all = np.zeros((N_total, 185), dtype=np.float64)

        # Unique videos in order of appearance
        unique_videos = df[video_col].unique()

        for vid in unique_videos:
            idx = df.index[df[video_col] == vid].to_numpy()
            sub_X = X_norm[idx]
            if time_col in df.columns:
                sub_t = df.loc[idx, time_col].to_numpy(dtype=np.float64)
            else:
                sub_t = None

            res = self.process_sequence(sub_X, timestamps=sub_t)
            z_oc_all[idx] = res["z_oc"]
            z_or_all[idx] = res["z_or"]
            z_hp_all[idx] = res["z_hp"]
            r_all[idx] = res["r"]
            valid_all[idx] = res["valid"]
            z_fused_all[idx] = res["z_fused_flat"]

        return {
            "z_oc": z_oc_all,
            "z_or": z_or_all,
            "z_hp": z_hp_all,
            "r": r_all,
            "valid": valid_all,
            "z_fused_flat": z_fused_all,
        }
