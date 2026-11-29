"""Causal Multi-Scale & Participant-Invariant Feature Engineering (V3).

Transforms the 38-dimensional 30-second window feature vector into a 115-dimensional
causal, wrap-invariant, modality-partitioned representation suitable for both
offline 24-fold LOSO evaluation and real-time streaming inference.

Strict guarantees:
  1. 100% causal within each video/session (no future window access).
  2. Exact session-boundary reset (no cross-video/cross-driver state bleeding).
  3. Exact mathematical equivalence between batch `transform_dataframe()` and
     step-by-step streaming `transform_step()`.
  4. Preserves raw tracking reliability rho in [0, 1] without robust-scaling distortion.
"""

from collections import deque
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

RAW_FEATURE_COLS: List[str] = [
    "face_detection_ratio", "missing_feature_ratio",
    "blink_count", "blink_rate_per_min", "mean_blink_duration",
    "perclos", "nodding_events", "head_sway_metric",
    "ear_mean", "ear_std", "ear_min", "ear_max", "ear_p10", "ear_p90",
    "mar_mean", "mar_std", "mar_min", "mar_max", "mar_p10", "mar_p90",
    "pitch_mean", "pitch_std", "pitch_min", "pitch_max", "pitch_p10", "pitch_p90",
    "yaw_mean", "yaw_std", "yaw_min", "yaw_max", "yaw_p10", "yaw_p90",
    "roll_mean", "roll_std", "roll_min", "roll_max", "roll_p10", "roll_p90",
]

_RAW_IDX: Dict[str, int] = {name: i for i, name in enumerate(RAW_FEATURE_COLS)}

OCULAR_BASE_COLS: List[str] = [
    "ear_mean", "ear_std", "ear_min", "ear_max", "ear_p10", "ear_p90",
    "perclos", "blink_count", "blink_rate_per_min", "mean_blink_duration",
    "ear_iqr", "ear_range", "ear_rel_drop", "ear_rel_p10", "ear_rel_min",
    "ear_cv", "ear_skew_proxy", "blink_total_dur", "perclos_per_blink", "long_closure_ratio",
]

ORAL_BASE_COLS: List[str] = [
    "mar_mean", "mar_std", "mar_max", "mar_p90", "mar_iqr", "mar_range", "mar_rel_max", "mar_cv",
]

HEAD_POSE_BASE_COLS: List[str] = [
    "pitch_upright_offset", "pitch_std", "yaw_abs", "yaw_iqr", "yaw_range",
    "roll_mean", "roll_iqr", "roll_range", "sway_log", "pose_disp_robust", "nodding_events",
]

CORE_DYN_OC: List[str] = [
    "perclos", "ear_mean", "ear_p10", "ear_std", "ear_rel_p10", "ear_rel_drop",
    "mean_blink_duration", "blink_rate_per_min", "long_closure_ratio",
]

CORE_DYN_OR: List[str] = ["mar_iqr", "mar_max"]

CORE_DYN_HP: List[str] = ["yaw_iqr", "roll_iqr", "sway_log", "pose_disp_robust"]


def _dyn_names(cols: List[str]) -> List[str]:
    return (
        [f"vel_{c}" for c in cols]
        + [f"t60_{c}" for c in cols]
        + [f"d120_{c}" for c in cols]
        + [f"ema_{c}" for c in cols]
        + [f"rmean_{c}" for c in cols]
    )


OCULAR_STREAM_COLS: List[str] = OCULAR_BASE_COLS + _dyn_names(CORE_DYN_OC)     # 20 + 45 = 65
ORAL_STREAM_COLS: List[str] = ORAL_BASE_COLS + _dyn_names(CORE_DYN_OR)         # 8 + 10 = 18
HEAD_POSE_STREAM_COLS: List[str] = HEAD_POSE_BASE_COLS + _dyn_names(CORE_DYN_HP)  # 11 + 20 = 31
JOINT_FEATURE_COLS_V3: List[str] = (
    OCULAR_STREAM_COLS + ORAL_STREAM_COLS + HEAD_POSE_STREAM_COLS + ["face_detection_ratio"]
)  # 65 + 18 + 31 + 1 = 115

_OC_CORE_POS = [OCULAR_BASE_COLS.index(c) for c in CORE_DYN_OC]
_OR_CORE_POS = [ORAL_BASE_COLS.index(c) for c in CORE_DYN_OR]
_HP_CORE_POS = [HEAD_POSE_BASE_COLS.index(c) for c in CORE_DYN_HP]


def compute_intra_window_blocks(x38: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute intra-window invariant features from a single 38D raw feature vector."""
    v = np.nan_to_num(np.asarray(x38, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if v.shape[0] != 38:
        raise ValueError(f"Expected 38 raw features, got {v.shape[0]}")

    rho = float(np.clip(v[_RAW_IDX["face_detection_ratio"]], 0.0, 1.0))

    # Ocular
    ear_mean = v[_RAW_IDX["ear_mean"]]
    ear_std = v[_RAW_IDX["ear_std"]]
    ear_min = v[_RAW_IDX["ear_min"]]
    ear_max = v[_RAW_IDX["ear_max"]]
    ear_p10 = v[_RAW_IDX["ear_p10"]]
    ear_p90 = v[_RAW_IDX["ear_p90"]]
    perclos = v[_RAW_IDX["perclos"]]
    blink_count = v[_RAW_IDX["blink_count"]]
    blink_rate = v[_RAW_IDX["blink_rate_per_min"]]
    mean_blink_dur = v[_RAW_IDX["mean_blink_duration"]]

    ear_iqr = ear_p90 - ear_p10
    ear_range = ear_max - ear_min
    denom_p90 = max(ear_p90, 0.05)
    ear_rel_drop = (ear_p90 - ear_mean) / denom_p90
    ear_rel_p10 = ear_p10 / denom_p90
    ear_rel_min = ear_min / denom_p90
    ear_cv = ear_std / max(ear_mean, 0.05)
    ear_skew_proxy = (ear_mean - ear_p10) / max(ear_iqr, 0.01)
    blink_total_dur = blink_count * mean_blink_dur
    perclos_per_blink = perclos / (blink_rate + 1.0)
    long_closure_ratio = float(np.clip(perclos - blink_total_dur / 30.0, 0.0, 1.0))

    oc_base = np.array([
        ear_mean, ear_std, ear_min, ear_max, ear_p10, ear_p90,
        perclos, blink_count, blink_rate, mean_blink_dur,
        ear_iqr, ear_range, ear_rel_drop, ear_rel_p10, ear_rel_min,
        ear_cv, ear_skew_proxy, blink_total_dur, perclos_per_blink, long_closure_ratio,
    ], dtype=np.float64)

    # Oral
    mar_mean = v[_RAW_IDX["mar_mean"]]
    mar_std = v[_RAW_IDX["mar_std"]]
    mar_min = v[_RAW_IDX["mar_min"]]
    mar_max = v[_RAW_IDX["mar_max"]]
    mar_p10 = v[_RAW_IDX["mar_p10"]]
    mar_p90 = v[_RAW_IDX["mar_p90"]]

    mar_iqr = mar_p90 - mar_p10
    mar_range = mar_max - mar_min
    mar_rel_max = mar_max / max(mar_p10, 0.002)
    mar_cv = mar_std / max(mar_mean, 0.002)

    or_base = np.array([
        mar_mean, mar_std, mar_max, mar_p90, mar_iqr, mar_range, mar_rel_max, mar_cv,
    ], dtype=np.float64)

    # Head pose (wrap-invariant)
    pitch_mean = v[_RAW_IDX["pitch_mean"]]
    pitch_std = v[_RAW_IDX["pitch_std"]]
    yaw_mean = v[_RAW_IDX["yaw_mean"]]
    yaw_min = v[_RAW_IDX["yaw_min"]]
    yaw_max = v[_RAW_IDX["yaw_max"]]
    yaw_p10 = v[_RAW_IDX["yaw_p10"]]
    yaw_p90 = v[_RAW_IDX["yaw_p90"]]
    roll_mean = v[_RAW_IDX["roll_mean"]]
    roll_min = v[_RAW_IDX["roll_min"]]
    roll_max = v[_RAW_IDX["roll_max"]]
    roll_p10 = v[_RAW_IDX["roll_p10"]]
    roll_p90 = v[_RAW_IDX["roll_p90"]]
    sway_raw = v[_RAW_IDX["head_sway_metric"]]
    nodding = v[_RAW_IDX["nodding_events"]]

    pitch_upright_offset = 180.0 - abs(pitch_mean)
    yaw_abs = abs(yaw_mean)
    yaw_iqr = yaw_p90 - yaw_p10
    yaw_range = yaw_max - yaw_min
    roll_iqr = roll_p90 - roll_p10
    roll_range = roll_max - roll_min
    sway_log = float(np.log1p(np.clip(sway_raw, 0.0, 500.0)))
    pose_disp_robust = yaw_iqr + roll_iqr

    hp_base = np.array([
        pitch_upright_offset, pitch_std, yaw_abs, yaw_iqr, yaw_range,
        roll_mean, roll_iqr, roll_range, sway_log, pose_disp_robust, nodding,
    ], dtype=np.float64)

    return oc_base, or_base, hp_base, rho


class _CausalStreamTracker:
    """Tracks causal multi-scale dynamics (vel, t60, d120, ema, rmean) for a single stream."""

    def __init__(self, dim: int, ema_alpha: float = 0.30):
        self.dim = dim
        self.ema_alpha = ema_alpha
        self.reset()

    def reset(self):
        self.history: deque = deque(maxlen=4)
        self.ema: Optional[np.ndarray] = None
        self.running_sum: np.ndarray = np.zeros(self.dim, dtype=np.float64)
        self.count: int = 0

    def step(self, x: np.ndarray) -> np.ndarray:
        self.count += 1
        self.running_sum += x
        rmean = x - (self.running_sum / self.count)

        if self.count == 1:
            vel = np.zeros(self.dim, dtype=np.float64)
            t60 = np.zeros(self.dim, dtype=np.float64)
            d120 = np.zeros(self.dim, dtype=np.float64)
            self.ema = x.copy()
        else:
            hist_arr = np.asarray(self.history, dtype=np.float64)
            vel = x - hist_arr[-1]
            t60 = x - np.mean(hist_arr[-min(2, len(hist_arr)):], axis=0)
            d120 = x - np.mean(hist_arr[-min(4, len(hist_arr)):], axis=0)
            self.ema = (1.0 - self.ema_alpha) * self.ema + self.ema_alpha * x

        self.history.append(x.copy())
        return np.concatenate([vel, t60, d120, self.ema, rmean])


class CausalFeatureEngineerV3:
    """Causal V3 feature engineer supporting exact batch and streaming execution."""

    def __init__(self, ema_alpha: float = 0.30):
        self.ema_alpha = float(ema_alpha)
        self._oc_tracker = _CausalStreamTracker(len(CORE_DYN_OC), self.ema_alpha)
        self._or_tracker = _CausalStreamTracker(len(CORE_DYN_OR), self.ema_alpha)
        self._hp_tracker = _CausalStreamTracker(len(CORE_DYN_HP), self.ema_alpha)

    def reset(self):
        """Reset all causal session histories at video/session boundaries."""
        self._oc_tracker.reset()
        self._or_tracker.reset()
        self._hp_tracker.reset()

    def transform_step(self, x38: np.ndarray) -> Dict[str, np.ndarray]:
        """Process one chronological 38D window causally and emit 115D + partitioned streams."""
        oc_base, or_base, hp_base, rho = compute_intra_window_blocks(x38)

        dyn_oc = self._oc_tracker.step(oc_base[_OC_CORE_POS])
        dyn_or = self._or_tracker.step(or_base[_OR_CORE_POS])
        dyn_hp = self._hp_tracker.step(hp_base[_HP_CORE_POS])

        z_oc = np.concatenate([oc_base, dyn_oc])[None, :]
        z_or = np.concatenate([or_base, dyn_or])[None, :]
        z_hp = np.concatenate([hp_base, dyn_hp])[None, :]
        r = np.array([[rho, 1.0 - rho, np.log1p(rho)]], dtype=np.float64)
        z_joint = np.hstack([z_oc, z_or, z_hp, np.array([[rho]], dtype=np.float64)])

        return {
            "z_oc": z_oc,
            "z_or": z_or,
            "z_hp": z_hp,
            "r": r,
            "z_joint": z_joint,
        }

    def transform_sequence(self, X38_seq: np.ndarray) -> Dict[str, np.ndarray]:
        """Process a single video sequence (N, 38) with automatic boundary reset."""
        self.reset()
        N = X38_seq.shape[0]
        z_oc = np.zeros((N, len(OCULAR_STREAM_COLS)), dtype=np.float64)
        z_or = np.zeros((N, len(ORAL_STREAM_COLS)), dtype=np.float64)
        z_hp = np.zeros((N, len(HEAD_POSE_STREAM_COLS)), dtype=np.float64)
        r = np.zeros((N, 3), dtype=np.float64)
        z_joint = np.zeros((N, len(JOINT_FEATURE_COLS_V3)), dtype=np.float64)

        for i in range(N):
            res = self.transform_step(X38_seq[i])
            z_oc[i] = res["z_oc"][0]
            z_or[i] = res["z_or"][0]
            z_hp[i] = res["z_hp"][0]
            r[i] = res["r"][0]
            z_joint[i] = res["z_joint"][0]

        return {"z_oc": z_oc, "z_or": z_or, "z_hp": z_hp, "r": r, "z_joint": z_joint}

    def transform_dataframe(
        self,
        df: pd.DataFrame,
        video_col: str = "video_id",
        raw_cols: Optional[List[str]] = None,
    ) -> Dict[str, np.ndarray]:
        """Process a multi-video DataFrame grouped strictly by video_id."""
        cols = raw_cols or RAW_FEATURE_COLS
        X38 = df[cols].to_numpy(dtype=np.float64)
        N = len(df)
        z_oc = np.zeros((N, len(OCULAR_STREAM_COLS)), dtype=np.float64)
        z_or = np.zeros((N, len(ORAL_STREAM_COLS)), dtype=np.float64)
        z_hp = np.zeros((N, len(HEAD_POSE_STREAM_COLS)), dtype=np.float64)
        r = np.zeros((N, 3), dtype=np.float64)
        z_joint = np.zeros((N, len(JOINT_FEATURE_COLS_V3)), dtype=np.float64)

        for vid in df[video_col].unique():
            pos = np.where((df[video_col] == vid).values)[0]
            seq_res = self.transform_sequence(X38[pos])
            z_oc[pos] = seq_res["z_oc"]
            z_or[pos] = seq_res["z_or"]
            z_hp[pos] = seq_res["z_hp"]
            r[pos] = seq_res["r"]
            z_joint[pos] = seq_res["z_joint"]

        return {"z_oc": z_oc, "z_or": z_or, "z_hp": z_hp, "r": r, "z_joint": z_joint}
