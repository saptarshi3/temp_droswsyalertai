"""Streaming Feature Aggregator for Live Video & Real-Time Driver Monitoring.

Bridges the frame-by-frame detector output with 30-second window ML features.
Maintains a rolling or tumbling buffer of frame measurements, tracking:
  - Face detection ratio & missing feature ratio
  - Timestamp-validated blinks (0.06s <= duration <= 0.80s)
  - PERCLOS (proportion of time eyes are >= 80% closed)
  - Timestamp-validated yawns (duration >= 1.0s)
  - Head kinematics (pitch/yaw/roll percentiles, nodding cycles, head sway)

Outputs the exact 38-feature vector required by PMTFF v2 and baseline models.
"""

from typing import Dict, Any, Optional, Tuple, List, Union
from collections import deque
import numpy as np

from ml.pmtff_v2.dynamics import FEATURE_COLS


class StreamingFeatureAggregator:
    """Aggregates frame-level computer vision metrics into 30-second window feature vectors."""

    def __init__(
        self,
        window_duration: float = 30.0,
        slide_step: Optional[float] = None,  # If None, operates as tumbling window (30s)
        ear_threshold: float = 0.21,
        mar_threshold: float = 0.60,
        min_blink_duration: float = 0.06,
        max_blink_duration: float = 0.80,
        min_yawn_duration: float = 1.0,
    ):
        self.window_duration = float(window_duration)
        self.slide_step = float(slide_step) if slide_step is not None else float(window_duration)
        self.ear_threshold = float(ear_threshold)
        self.mar_threshold = float(mar_threshold)
        self.min_blink_dur = float(min_blink_duration)
        self.max_blink_dur = float(max_blink_duration)
        self.min_yawn_dur = float(min_yawn_duration)

        # Buffers
        self.frame_buffer = deque()

        # State tracking across frames
        self.in_blink = False
        self.blink_start_time: Optional[float] = None
        self.completed_blinks: List[Tuple[float, float]] = []  # (timestamp, duration)

        self.in_yawn = False
        self.yawn_start_time: Optional[float] = None
        self.completed_yawns: List[Tuple[float, float]] = []  # (timestamp, duration)

        self.window_start_time: Optional[float] = None
        self.last_emitted_time: Optional[float] = None
        self.total_frames_seen: int = 0
        self.last_tracking_quality: float = 1.0

    def reset(self):
        """Reset all aggregation buffers and state machines."""
        self.frame_buffer.clear()
        self.in_blink = False
        self.blink_start_time = None
        self.completed_blinks.clear()
        self.in_yawn = False
        self.yawn_start_time = None
        self.completed_yawns.clear()
        self.window_start_time = None
        self.last_emitted_time = None
        self.total_frames_seen = 0
        self.last_tracking_quality = 1.0

    def get_window_progress(self, current_time: float) -> Tuple[float, float, float]:
        """Return (elapsed_seconds, window_duration, progress_ratio)."""
        if self.window_start_time is None:
            return 0.0, self.window_duration, 0.0
        elapsed = max(0.0, float(current_time) - self.window_start_time)
        progress = min(1.0, elapsed / self.window_duration)
        return elapsed, self.window_duration, progress

    def add_frame(
        self,
        timestamp: float,
        ear: float,
        mar: float,
        pitch: float,
        yaw: float,
        roll: float,
        face_detected: bool,
    ) -> Optional[np.ndarray]:
        """Add a single frame measurement and check if a feature window is ready.

        Args:
            timestamp: Monotonic or video timestamp in seconds.
            ear: Eye Aspect Ratio.
            mar: Mouth Aspect Ratio.
            pitch: Head pitch in degrees.
            yaw: Head yaw in degrees.
            roll: Head roll in degrees.
            face_detected: Boolean indicator of successful facial landmark detection.

        Returns:
            (38,) numpy array of window features if a window has completed, else None.
        """
        self.total_frames_seen += 1
        t = float(timestamp)

        if self.window_start_time is None:
            self.window_start_time = t

        # Blink state tracking
        if face_detected:
            if ear < self.ear_threshold:
                if not self.in_blink:
                    self.in_blink = True
                    self.blink_start_time = t
            else:
                if self.in_blink:
                    dur = t - (self.blink_start_time if self.blink_start_time is not None else t)
                    if self.min_blink_dur <= dur <= self.max_blink_dur:
                        self.completed_blinks.append((t, dur))
                    self.in_blink = False
                    self.blink_start_time = None

            # Yawn state tracking
            if mar > self.mar_threshold:
                if not self.in_yawn:
                    self.in_yawn = True
                    self.yawn_start_time = t
            else:
                if self.in_yawn:
                    dur = t - (self.yawn_start_time if self.yawn_start_time is not None else t)
                    if dur >= self.min_yawn_dur:
                        self.completed_yawns.append((t, dur))
                    self.in_yawn = False
                    self.yawn_start_time = None
        else:
            # Face lost - reset ongoing closures to prevent invalid duration accumulation
            self.in_blink = False
            self.blink_start_time = None
            self.in_yawn = False
            self.yawn_start_time = None

        self.frame_buffer.append({
            "t": t,
            "ear": float(ear) if face_detected else np.nan,
            "mar": float(mar) if face_detected else np.nan,
            "pitch": float(pitch) if face_detected else np.nan,
            "yaw": float(yaw) if face_detected else np.nan,
            "roll": float(roll) if face_detected else np.nan,
            "face_detected": bool(face_detected),
        })

        # Check if window is ready
        elapsed = t - self.window_start_time
        if elapsed >= self.window_duration:
            features = self._compute_window_features(self.window_start_time, t)
            self.last_emitted_time = t

            # Advance window
            cutoff = self.window_start_time + self.slide_step
            while self.frame_buffer and self.frame_buffer[0]["t"] < cutoff:
                self.frame_buffer.popleft()

            # Clean completed events older than window start
            self.completed_blinks = [b for b in self.completed_blinks if b[0] >= cutoff]
            self.completed_yawns = [y for y in self.completed_yawns if y[0] >= cutoff]

            if self.frame_buffer:
                self.window_start_time = self.frame_buffer[0]["t"]
            else:
                self.window_start_time = t

            return features

        return None

    def _compute_window_features(self, t_start: float, t_end: float) -> np.ndarray:
        """Compute the 38 numerical features across the buffered frames."""
        frames = list(self.frame_buffer)
        total_frames = len(frames)
        if total_frames == 0:
            return np.zeros(len(FEATURE_COLS), dtype=np.float64)

        detected_count = sum(1 for f in frames if f["face_detected"])
        face_detection_ratio = detected_count / total_frames
        missing_feature_ratio = 1.0 - face_detection_ratio
        self.last_tracking_quality = face_detection_ratio

        # Filter detected values
        ears = [f["ear"] for f in frames if f["face_detected"] and not np.isnan(f["ear"])]
        mars = [f["mar"] for f in frames if f["face_detected"] and not np.isnan(f["mar"])]
        pitches = [f["pitch"] for f in frames if f["face_detected"] and not np.isnan(f["pitch"])]
        yaws = [f["yaw"] for f in frames if f["face_detected"] and not np.isnan(f["yaw"])]
        rolls = [f["roll"] for f in frames if f["face_detected"] and not np.isnan(f["roll"])]

        # Blink metrics
        window_blinks = [b for b in self.completed_blinks if t_start <= b[0] <= t_end]
        blink_count = len(window_blinks)
        win_duration_min = max((t_end - t_start) / 60.0, 1e-3)
        blink_rate_per_min = blink_count / win_duration_min
        mean_blink_dur = np.mean([b[1] for b in window_blinks]) if blink_count > 0 else 0.0

        # PERCLOS: percentage of frames with EAR < threshold among detected frames
        if ears:
            perclos = sum(1 for e in ears if e < self.ear_threshold) / len(ears)
        else:
            perclos = 0.0

        def stats_6(arr: List[float], default_val: float = 0.0) -> Tuple[float, float, float, float, float, float]:
            if not arr:
                return default_val, 0.0, default_val, default_val, default_val, default_val
            np_arr = np.array(arr)
            return (
                float(np.mean(np_arr)),
                float(np.std(np_arr)),
                float(np.min(np_arr)),
                float(np.max(np_arr)),
                float(np.percentile(np_arr, 10)),
                float(np.percentile(np_arr, 90)),
            )

        ear_stats = stats_6(ears, default_val=0.0)
        mar_stats = stats_6(mars, default_val=0.0)
        pitch_stats = stats_6(pitches, default_val=0.0)
        yaw_stats = stats_6(yaws, default_val=0.0)
        roll_stats = stats_6(rolls, default_val=0.0)

        # Nodding events: match offline extractor (quick downward pitch dips < -15 deg)
        nodding_events = 0
        if len(pitches) > 10:
            nodding_events = int(np.sum(np.diff(pitches) < -15.0))

        # Head sway metric: mean absolute angular velocity (deg/s) matching offline extractor
        valid_frames = [
            f for f in frames
            if f["face_detected"] and not (np.isnan(f["pitch"]) or np.isnan(f["yaw"]) or np.isnan(f["roll"]))
        ]
        if len(valid_frames) >= 2:
            p_vels, y_vels, r_vels = [0.0], [0.0], [0.0]
            for k in range(1, len(valid_frames)):
                dt = valid_frames[k]["t"] - valid_frames[k - 1]["t"]
                if dt > 0:
                    p_vels.append(abs((valid_frames[k]["pitch"] - valid_frames[k - 1]["pitch"]) / dt))
                    y_vels.append(abs((valid_frames[k]["yaw"] - valid_frames[k - 1]["yaw"]) / dt))
                    r_vels.append(abs((valid_frames[k]["roll"] - valid_frames[k - 1]["roll"]) / dt))
            head_sway = float(np.mean(p_vels) + np.mean(y_vels) + np.mean(r_vels))
        else:
            head_sway = 0.0

        # Assemble features matching FEATURE_COLS order:
        feature_dict = {
            "face_detection_ratio": face_detection_ratio,
            "missing_feature_ratio": missing_feature_ratio,
            "blink_count": float(blink_count),
            "blink_rate_per_min": blink_rate_per_min,
            "mean_blink_duration": mean_blink_dur,
            "perclos": perclos,
            "nodding_events": float(nodding_events),
            "head_sway_metric": head_sway,
            "ear_mean": ear_stats[0],
            "ear_std": ear_stats[1],
            "ear_min": ear_stats[2],
            "ear_max": ear_stats[3],
            "ear_p10": ear_stats[4],
            "ear_p90": ear_stats[5],
            "mar_mean": mar_stats[0],
            "mar_std": mar_stats[1],
            "mar_min": mar_stats[2],
            "mar_max": mar_stats[3],
            "mar_p10": mar_stats[4],
            "mar_p90": mar_stats[5],
            "pitch_mean": pitch_stats[0],
            "pitch_std": pitch_stats[1],
            "pitch_min": pitch_stats[2],
            "pitch_max": pitch_stats[3],
            "pitch_p10": pitch_stats[4],
            "pitch_p90": pitch_stats[5],
            "yaw_mean": yaw_stats[0],
            "yaw_std": yaw_stats[1],
            "yaw_min": yaw_stats[2],
            "yaw_max": yaw_stats[3],
            "yaw_p10": yaw_stats[4],
            "yaw_p90": yaw_stats[5],
            "roll_mean": roll_stats[0],
            "roll_std": roll_stats[1],
            "roll_min": roll_stats[2],
            "roll_max": roll_stats[3],
            "roll_p10": roll_stats[4],
            "roll_p90": roll_stats[5],
        }

        feature_vector = np.array([feature_dict[col] for col in FEATURE_COLS], dtype=np.float64)
        return feature_vector
