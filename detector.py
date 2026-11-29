"""Core computer-vision engine for DrowsyAlert AI.

Combines real-time facial landmark tracking, eye aspect ratio (EAR), mouth aspect
ratio (MAR), and SolvePnP 3D head-pose kinematics with continuous streaming feature
aggregation and unified ML model inference.

Features:
  - MediaPipe Face Mesh landmark extraction with iris refinement.
  - Multi-layer visual tracking overlay: facial mesh, eye contours, iris markers,
    and 3D projected head-pose axes (X: Pitch, Y: Yaw, Z: Roll).
  - Explicit lifecycle management (`close()`, `__enter__`, `__exit__`).
  - Separation of rule-based heuristic alerts and trained ML window inference.
  - StreamingFeatureAggregator integration with 30-second window feature generation.
  - Unified ModelInferenceEngine integration (Random Forest baseline & PMTFF v2).
"""

import time
from collections import deque
from typing import Dict, Any, Optional, Tuple, List, Union

import cv2
import numpy as np
import mediapipe as mp

from ml.pmtff_v2.streaming import StreamingFeatureAggregator
from ml.inference_engine import ModelInferenceEngine

# ---------------------------------------------------------------- #
# Landmark index groups (MediaPipe Face Mesh, 468/478 points)
# ---------------------------------------------------------------- #
# order: [outer-corner, top, top, inner-corner, bottom, bottom]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_IRIS = [469, 470, 471, 472]
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS_CENTER = 468
LEFT_IRIS_CENTER = 473

MOUTH = {"top": 13, "bottom": 14, "left": 61, "right": 291}
LIPS_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
NOSE_BRIDGE = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2]

# Generic 3-D face model (mm) used for solvePnP head-pose estimation.
FACE_3D_MODEL = np.array([
    (0.0, 0.0, 0.0),           # Nose tip            - landmark 1
    (0.0, -330.0, -65.0),      # Chin                - landmark 152
    (-225.0, 170.0, -135.0),   # Left eye corner     - landmark 33
    (225.0, 170.0, -135.0),    # Right eye corner    - landmark 263
    (-150.0, -150.0, -125.0),  # Left mouth corner   - landmark 61
    (150.0, -150.0, -125.0),   # Right mouth corner  - landmark 291
], dtype=np.float64)
POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]


def _dist(a, b):
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def _eye_aspect_ratio(points, idx):
    p1, p2, p3, p4, p5, p6 = (points[i] for i in idx)
    horiz = max(2.0 * _dist(p1, p4), 1e-6)
    return (_dist(p2, p6) + _dist(p3, p5)) / horiz


def _mouth_aspect_ratio(points):
    top, bottom = points[MOUTH["top"]], points[MOUTH["bottom"]]
    left, right = points[MOUTH["left"]], points[MOUTH["right"]]
    horiz = max(_dist(left, right), 1e-6)
    return _dist(top, bottom) / horiz


class DriverMonitor:
    """Stateful per-video-stream monitor with visual tracking and ML inference."""

    def __init__(
        self,
        calibration_seconds: float = 3.0,
        ear_consec_frames: int = 15,
        perclos_window_s: float = 60.0,
        sway_window_s: float = 20.0,
        blink_low_rate_thresh: float = 5.0,
        sway_std_thresh: float = 4.5,
        mar_thresh: float = 0.6,
        impairment_min_observation_s: float = 30.0,
        feature_aggregator: Optional[StreamingFeatureAggregator] = None,
        inference_engine: Optional[ModelInferenceEngine] = None,
        ml_model: Any = None,  # For backwards compatibility with tests
        auto_init_ml: bool = True,
        overlay_mode: str = "mesh_and_axes",  # 'full_mesh', 'key_landmarks', 'mesh_and_axes', 'eye_emphasis', 'minimal'
        show_hud: bool = True,
    ):
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.ear_consec_frames = ear_consec_frames
        self.perclos_window_s = perclos_window_s
        self.sway_window_s = sway_window_s
        self.blink_low_rate_thresh = blink_low_rate_thresh
        self.sway_std_thresh = sway_std_thresh
        self.mar_thresh = mar_thresh
        self.calibration_seconds = calibration_seconds
        self.impairment_min_observation_s = impairment_min_observation_s

        self.overlay_mode = overlay_mode
        self.show_hud = show_hud

        # Initialize or accept StreamingFeatureAggregator
        if feature_aggregator is not None:
            self.feature_aggregator = feature_aggregator
        else:
            self.feature_aggregator = StreamingFeatureAggregator(window_duration=30.0)

        # Initialize or accept ModelInferenceEngine
        if inference_engine is not None:
            self.inference_engine = inference_engine
        elif ml_model is not None:
            # Backwards compatibility: wrap passed ml_model if already an engine or estimator
            if hasattr(ml_model, "predict_window"):
                self.inference_engine = ml_model
            else:
                self.inference_engine = None
                self.ml_model = ml_model
        elif auto_init_ml:
            try:
                self.inference_engine = ModelInferenceEngine(model_type="causal_rf_v4")
            except Exception:
                try:
                    self.inference_engine = ModelInferenceEngine(model_type="random_forest")
                except Exception:
                    self.inference_engine = None
        else:
            self.inference_engine = None

        self.ml_model = getattr(self.inference_engine, "model", ml_model)

        self._start_time = time.time()
        self._calibrated = False
        self._calibrated_at = None
        self._calib_values = []
        self.ear_thresh = 0.21  # sane fallback until calibration finishes

        self._ear_hist = deque()      # (t, ear)
        self._pose_hist = deque()     # (t, yaw, pitch)
        self._blink_times = deque()   # timestamps of completed blinks
        self._blink_durations = deque()  # duration of completed blinks
        self._yawn_times = deque()    # timestamps of yawns

        self._below_thresh_frames = 0
        self._blink_start_time = None
        self._yawn_start_time = None
        self._eye_closed_prev = False
        self._mouth_open_prev = False

        # Pose projection state
        self._last_rvec = None
        self._last_tvec = None
        self._last_cam_matrix = None
        self._last_dist_coeffs = None
        self._last_rq_pose = (0.0, 0.0, 0.0)

        self.last_status: Dict[str, Any] = {}
        self.latest_window_features: Optional[np.ndarray] = None
        self.latest_ml_result: Optional[Dict[str, Any]] = None

    def close(self):
        """Explicitly release MediaPipe and native resources."""
        if hasattr(self, "face_mesh") and self.face_mesh is not None:
            try:
                self.face_mesh.close()
            except Exception:
                pass
            self.face_mesh = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    # ------------------------------------------------------------ #
    def process(self, frame: Optional[np.ndarray]) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """Process one camera frame, updating tracking, heuristics, and ML inference."""
        if frame is None:
            status = {
                "state": "CAMERA_DISCONNECTED",
                "heuristic_status": "CAMERA_DISCONNECTED",
                "face_found": False,
                "calibrating": False,
                "ear": None, "ear_left": None, "ear_right": None, "eye_state": "UNKNOWN",
                "mar": None, "yaw": None, "pitch": None, "roll": None,
                "blink_rate": 0.0, "perclos": 0.0,
                "drowsy_alert": False, "fatigue_warning": False,
                "impairment_warning": False,
                "ml_status": "UNAVAILABLE",
                "ml_prediction": None,
                "ml_probabilities": None,
                "ml_confidence": None,
                "ml_model_name": self.inference_engine.model_name if self.inference_engine else "None",
                "ml_readiness": 0.0,
                "ml_warmup_seconds": 0.0,
                "tracking_quality": 0.0,
                "message": "Camera disconnected or empty frame",
            }
            self.last_status = status
            return frame, status

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb) if self.face_mesh is not None else None

        now = time.time()

        if results is None or not results.multi_face_landmarks:
            # Face lost: reset closure counters and active timers
            self._below_thresh_frames = 0
            self._eye_closed_prev = False
            self._mouth_open_prev = False
            self._blink_start_time = None
            self._yawn_start_time = None
            self._last_rvec = None

            if self.feature_aggregator is not None:
                win_feat = self.feature_aggregator.add_frame(
                    timestamp=now, ear=0.0, mar=0.0, pitch=0.0, yaw=0.0, roll=0.0, face_detected=False
                )
                if win_feat is not None:
                    self.latest_window_features = win_feat
                    if self.inference_engine is not None:
                        try:
                            self.latest_ml_result = self.inference_engine.predict_window(
                                win_feat, tracking_quality=self.feature_aggregator.last_tracking_quality
                            )
                        except Exception:
                            pass

            ml_res_status = self.latest_ml_result.get("status") if self.latest_ml_result else None
            status = {
                "state": "FACE_NOT_DETECTED",
                "heuristic_status": "FACE_NOT_DETECTED",
                "face_found": False,
                "calibrating": not self._calibrated,
                "ear": None, "ear_left": None, "ear_right": None, "eye_state": "UNKNOWN",
                "mar": None, "yaw": None, "pitch": None, "roll": None,
                "blink_rate": 0.0, "perclos": 0.0,
                "drowsy_alert": False, "fatigue_warning": False,
                "impairment_warning": False,
                "ml_status": ml_res_status if ml_res_status in ("PREDICTING", "UNABLE_TO_ASSESS") else ("ML_WARMING_UP" if self.inference_engine else "UNAVAILABLE"),
                "ml_prediction": self.latest_ml_result.get("predicted_class_name") if ml_res_status == "PREDICTING" else None,
                "ml_probabilities": self.latest_ml_result.get("probabilities") if ml_res_status == "PREDICTING" else None,
                "ml_confidence": self.latest_ml_result.get("confidence") if ml_res_status == "PREDICTING" else None,
                "ml_model_name": self.inference_engine.model_name if self.inference_engine else "None",
                "ml_readiness": 1.0 if self.latest_ml_result else (self.feature_aggregator.get_window_progress(now)[2] if self.feature_aggregator else 0.0),
                "ml_warmup_seconds": 30.0 if self.latest_ml_result else (round(self.feature_aggregator.get_window_progress(now)[0], 1) if self.feature_aggregator else 0.0),
                "tracking_quality": self.feature_aggregator.last_tracking_quality if self.feature_aggregator else 0.0,
                "message": "No face detected",
            }
            self.last_status = status
            return frame, status

        # Face detected
        lm = results.multi_face_landmarks[0].landmark
        points = [(p.x * w, p.y * h) for p in lm]

        ear_right = _eye_aspect_ratio(points, RIGHT_EYE)
        ear_left = _eye_aspect_ratio(points, LEFT_EYE)
        ear = (ear_right + ear_left) / 2.0
        eye_state = "CLOSED" if ear < self.ear_thresh else "OPEN"

        mar = _mouth_aspect_ratio(points)
        yaw, pitch, roll = self._head_pose(points, w, h)
        rq_pitch, rq_yaw, rq_roll = self._last_rq_pose

        # Streaming feature aggregation & ML inference (uses RQDecomp3x3 Euler angles matching offline training)
        if self.feature_aggregator is not None:
            win_feat = self.feature_aggregator.add_frame(
                timestamp=now, ear=ear, mar=mar, pitch=rq_pitch, yaw=rq_yaw, roll=rq_roll, face_detected=True
            )
            if win_feat is not None:
                self.latest_window_features = win_feat
                if self.inference_engine is not None:
                    try:
                        self.latest_ml_result = self.inference_engine.predict_window(
                            win_feat, tracking_quality=self.feature_aggregator.last_tracking_quality
                        )
                    except Exception as e:
                        print(f"ML inference error: {e}")

        # Calibration phase (learn driver baseline open-eye EAR)
        if not self._calibrated:
            self._calib_values.append(ear)
            if now - self._start_time >= self.calibration_seconds:
                baseline = float(np.mean(self._calib_values))
                self.ear_thresh = max(0.15, baseline * 0.75)
                self._calibrated = True
                self._calibrated_at = now
            status = {
                "state": "INITIALIZING",
                "heuristic_status": "INITIALIZING",
                "face_found": True,
                "calibrating": True,
                "ear": round(ear, 3), "ear_left": round(ear_left, 3), "ear_right": round(ear_right, 3),
                "eye_state": eye_state,
                "mar": round(mar, 3), "yaw": round(yaw, 1), "pitch": round(pitch, 1), "roll": round(roll, 1),
                "blink_rate": 0.0, "perclos": 0.0,
                "drowsy_alert": False, "fatigue_warning": False, "impairment_warning": False,
                "ml_status": "ML_WARMING_UP" if self.inference_engine else "UNAVAILABLE",
                "ml_prediction": None, "ml_probabilities": None, "ml_confidence": None,
                "ml_model_name": self.inference_engine.model_name if self.inference_engine else "None",
                "ml_readiness": round(self.feature_aggregator.get_window_progress(now)[2], 3) if self.feature_aggregator else 0.0,
                "ml_warmup_seconds": round(self.feature_aggregator.get_window_progress(now)[0], 1) if self.feature_aggregator else 0.0,
                "tracking_quality": 1.0,
                "message": "Calibrating baseline... look normally at camera",
            }
            self._draw(frame, points, status)
            self.last_status = status
            return frame, status

        # Update rolling histories
        self._ear_hist.append((now, ear))
        self._pose_hist.append((now, yaw, pitch))
        self._trim_tuples(self._ear_hist, self.perclos_window_s)
        self._trim_tuples(self._pose_hist, self.sway_window_s)
        self._trim_scalars(self._blink_times, self.perclos_window_s)
        self._trim_scalars(self._blink_durations, self.perclos_window_s)
        self._trim_scalars(self._yawn_times, 300)

        # Timestamp-based blink detection
        eye_closed = ear < self.ear_thresh
        if eye_closed:
            self._below_thresh_frames += 1
            if self._blink_start_time is None:
                self._blink_start_time = now
        else:
            if self._eye_closed_prev and self._blink_start_time is not None:
                blink_dur = now - self._blink_start_time
                if 0.06 <= blink_dur <= 0.80:
                    self._blink_times.append(now)
                    self._blink_durations.append(blink_dur)
            self._below_thresh_frames = 0
            self._blink_start_time = None
        self._eye_closed_prev = eye_closed

        drowsy_alert = self._below_thresh_frames >= self.ear_consec_frames

        # Timestamp-based yawn detection
        mouth_open = mar > self.mar_thresh
        if mouth_open:
            if self._yawn_start_time is None:
                self._yawn_start_time = now
        else:
            if self._mouth_open_prev and self._yawn_start_time is not None:
                yawn_dur = now - self._yawn_start_time
                if yawn_dur >= 1.0:
                    self._yawn_times.append(now)
            self._yawn_start_time = None
        self._mouth_open_prev = mouth_open

        perclos = self._perclos()
        blink_rate = self._blink_rate()
        sway_std = self._sway_std()
        yawns_recent = len(self._yawn_times)

        fatigue_warning = (perclos > 0.15) or (yawns_recent >= 3)

        observed_long_enough = (
            now - self._calibrated_at >= self.impairment_min_observation_s
        )
        pose_span_ok = (
            len(self._pose_hist) > 10 and
            (self._pose_hist[-1][0] - self._pose_hist[0][0]) >= self.sway_window_s * 0.8
        )
        impairment_warning = (
            observed_long_enough and pose_span_ok and
            blink_rate < self.blink_low_rate_thresh and
            sway_std is not None and sway_std > self.sway_std_thresh
        )

        # Heuristic decision
        if drowsy_alert:
            current_state = "DROWSY"
            msg = "DROWSINESS DETECTED - EYES CLOSED!"
        elif impairment_warning or fatigue_warning:
            current_state = "LOW_VIGILANCE"
            msg = "POSSIBLE IMPAIRMENT - unstable posture" if impairment_warning else "FATIGUE BUILDING - take a break"
        else:
            current_state = "ALERT"
            msg = "Driver appears alert"

        # ML status decision
        if self.latest_ml_result is not None:
            ml_status = self.latest_ml_result.get("status", "PREDICTING")
            if ml_status == "UNABLE_TO_ASSESS":
                ml_pred = None
                ml_probs = None
                ml_conf = None
            else:
                ml_pred = self.latest_ml_result["predicted_class_name"]
                ml_probs = self.latest_ml_result["probabilities"]
                ml_conf = self.latest_ml_result["confidence"]
            ml_model_name = self.latest_ml_result["model_name"]
            ml_readiness = 1.0
            ml_warmup_sec = 30.0
        elif self.inference_engine is not None and self.feature_aggregator is not None:
            elapsed, target, progress = self.feature_aggregator.get_window_progress(now)
            ml_status = "ML_WARMING_UP"
            ml_pred = None
            ml_probs = None
            ml_conf = None
            ml_model_name = self.inference_engine.model_name
            ml_readiness = round(progress, 3)
            ml_warmup_sec = round(elapsed, 1)
        else:
            ml_status = "UNAVAILABLE"
            ml_pred = None
            ml_probs = None
            ml_conf = None
            ml_model_name = "None"
            ml_readiness = 0.0
            ml_warmup_sec = 0.0

        status = {
            "state": current_state,
            "heuristic_status": current_state,
            "face_found": True,
            "calibrating": False,
            "ear": round(ear, 3),
            "ear_left": round(ear_left, 3),
            "ear_right": round(ear_right, 3),
            "eye_state": eye_state,
            "mar": round(mar, 3),
            "yaw": round(yaw, 1),
            "pitch": round(pitch, 1),
            "roll": round(roll, 1),
            "blink_rate": round(blink_rate, 1),
            "perclos": round(perclos * 100, 1),
            "drowsy_alert": drowsy_alert,
            "fatigue_warning": fatigue_warning,
            "impairment_warning": impairment_warning,
            "ml_status": ml_status,
            "ml_prediction": ml_pred,
            "ml_probabilities": ml_probs,
            "ml_confidence": ml_conf,
            "ml_model_name": ml_model_name,
            "ml_readiness": ml_readiness,
            "ml_warmup_seconds": ml_warmup_sec,
            "tracking_quality": round(self.feature_aggregator.last_tracking_quality, 3) if self.feature_aggregator else 1.0,
            "message": msg,
        }

        self._draw(frame, points, status)
        self.last_status = status
        return frame, status

    # ------------------------------------------------------------ #
    def _head_pose(self, points, w, h) -> Tuple[float, float, float]:
        """Compute 3D head pose and store projection matrices for visual rendering."""
        image_pts = np.array([points[i] for i in POSE_LANDMARKS], dtype=np.float64)
        focal_length = w
        camera_matrix = np.array([
            [focal_length, 0, w / 2],
            [0, focal_length, h / 2],
            [0, 0, 1],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1))

        ok, rvec, tvec = cv2.solvePnP(
            FACE_3D_MODEL, image_pts, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_SQPNP
        )
        if not ok:
            return 0.0, 0.0, 0.0

        self._last_rvec = rvec
        self._last_tvec = tvec
        self._last_cam_matrix = camera_matrix
        self._last_dist_coeffs = dist_coeffs

        rmat, _ = cv2.Rodrigues(rvec)
        rq_angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
        self._last_rq_pose = (float(rq_angles[0]), float(rq_angles[1]), float(rq_angles[2]))

        sy = np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
        pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))
        yaw = np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0]))
        roll = np.degrees(np.arctan2(rmat[2, 1], rmat[2, 2]))
        return float(yaw), float(pitch), float(roll)

    def _perclos(self):
        if not self._ear_hist:
            return 0.0
        closed = sum(1 for _, e in self._ear_hist if e < self.ear_thresh)
        return closed / len(self._ear_hist)

    def _blink_rate(self):
        if not self._blink_times:
            return 0.0
        return len(self._blink_times) * (60.0 / self.perclos_window_s)

    def _sway_std(self):
        if len(self._pose_hist) < 5:
            return None
        yaws = [p[1] for p in self._pose_hist]
        pitches = [p[2] for p in self._pose_hist]
        return float(np.std(yaws) + np.std(pitches))

    @staticmethod
    def _trim_tuples(dq, window_s):
        now = time.time()
        while dq and (now - dq[0][0]) > window_s:
            dq.popleft()

    @staticmethod
    def _trim_scalars(dq, window_s):
        now = time.time()
        while dq and (now - dq[0]) > window_s:
            dq.popleft()

    # ------------------------------------------------------------ #
    def _draw(self, frame: np.ndarray, points: List[Tuple[float, float]], status: Dict[str, Any]):
        """Render high-fidelity tracking visualisations directly on camera frame."""
        h, w = frame.shape[:2]

        # 1. Eye Contours & Landmarks
        if self.overlay_mode != "minimal":
            eye_color = (0, 0, 255) if status.get("eye_state") == "CLOSED" else (0, 255, 0)

            # Right eye contour
            r_pts = np.array([points[i] for i in RIGHT_EYE], dtype=np.int32)
            cv2.polylines(frame, [r_pts], isClosed=True, color=eye_color, thickness=2)
            for i in RIGHT_EYE:
                cv2.circle(frame, (int(points[i][0]), int(points[i][1])), 2, (0, 255, 255), -1)

            # Left eye contour
            l_pts = np.array([points[i] for i in LEFT_EYE], dtype=np.int32)
            cv2.polylines(frame, [l_pts], isClosed=True, color=eye_color, thickness=2)
            for i in LEFT_EYE:
                cv2.circle(frame, (int(points[i][0]), int(points[i][1])), 2, (0, 255, 255), -1)

            # Irises (if available)
            if len(points) > 473:
                cv2.circle(frame, (int(points[RIGHT_IRIS_CENTER][0]), int(points[RIGHT_IRIS_CENTER][1])), 3, (255, 255, 0), -1)
                cv2.circle(frame, (int(points[LEFT_IRIS_CENTER][0]), int(points[LEFT_IRIS_CENTER][1])), 3, (255, 255, 0), -1)

            # Eye status labels
            r_center = (int(points[33][0]) - 50, int(points[33][1]) - 10)
            l_center = (int(points[263][0]) + 10, int(points[263][1]) - 10)
            cv2.putText(frame, f"R:{status.get('ear_right')}", r_center, cv2.FONT_HERSHEY_SIMPLEX, 0.45, eye_color, 1)
            cv2.putText(frame, f"L:{status.get('ear_left')}", l_center, cv2.FONT_HERSHEY_SIMPLEX, 0.45, eye_color, 1)

            # 2. Facial Contours / Mesh
            if self.overlay_mode in ("full_mesh", "mesh_and_axes"):
                # Lips contour
                lips_pts = np.array([points[i] for i in LIPS_OUTER], dtype=np.int32)
                cv2.polylines(frame, [lips_pts], isClosed=True, color=(255, 180, 0), thickness=1)

                # Nose ridge
                nose_pts = np.array([points[i] for i in NOSE_BRIDGE], dtype=np.int32)
                cv2.polylines(frame, [nose_pts], isClosed=False, color=(200, 200, 200), thickness=1)

                # Face oval
                oval_pts = np.array([points[i] for i in FACE_OVAL], dtype=np.int32)
                cv2.polylines(frame, [oval_pts], isClosed=True, color=(160, 160, 160), thickness=1)

            if self.overlay_mode == "full_mesh":
                for pt in points[:468]:
                    cv2.circle(frame, (int(pt[0]), int(pt[1])), 1, (200, 200, 0), -1)

            # 3. 3D Head-Pose Axes (X: Pitch/Right, Y: Yaw/Down, Z: Forward Depth)
            if self.overlay_mode in ("mesh_and_axes", "full_mesh", "key_landmarks"):
                if (
                    self._last_rvec is not None
                    and self._last_tvec is not None
                    and self._last_cam_matrix is not None
                ):
                    axis_len = 110.0
                    axis_3d = np.array([
                        [0.0, 0.0, 0.0],           # Origin (nose tip)
                        [axis_len, 0.0, 0.0],       # X axis (Pitch / Right)
                        [0.0, -axis_len, 0.0],      # Y axis (Yaw / Down)
                        [0.0, 0.0, -axis_len],      # Z axis (Roll / Forward)
                    ], dtype=np.float64)

                    proj_pts, _ = cv2.projectPoints(
                        axis_3d,
                        self._last_rvec,
                        self._last_tvec,
                        self._last_cam_matrix,
                        self._last_dist_coeffs,
                    )
                    proj = proj_pts.reshape(-1, 2)
                    p_orig = (int(proj[0][0]), int(proj[0][1]))
                    p_x = (int(proj[1][0]), int(proj[1][1]))
                    p_y = (int(proj[2][0]), int(proj[2][1]))
                    p_z = (int(proj[3][0]), int(proj[3][1]))

                    # Red X axis
                    cv2.arrowedLine(frame, p_orig, p_x, (0, 0, 255), 2, tipLength=0.2)
                    cv2.putText(frame, "X", p_x, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

                    # Green Y axis
                    cv2.arrowedLine(frame, p_orig, p_y, (0, 255, 0), 2, tipLength=0.2)
                    cv2.putText(frame, "Y", p_y, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

                    # Blue Z axis
                    cv2.arrowedLine(frame, p_orig, p_z, (255, 0, 0), 2, tipLength=0.2)
                    cv2.putText(frame, "Z", p_z, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)

        # 4. Real-Time HUD Panel
        if self.show_hud:
            overlay = frame.copy()
            hud_h = 75
            # Top banner
            cv2.rectangle(overlay, (0, 0), (w, hud_h), (25, 25, 25), -1)
            # Bottom banner
            cv2.rectangle(overlay, (0, h - 55), (w, h), (25, 25, 25), -1)
            cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

            # Top Banner Content
            state = status.get("heuristic_status", "MONITORING")
            if state == "DROWSY":
                badge_color = (0, 0, 230)
                badge_text = "DROWSY - ALARM"
            elif state == "LOW_VIGILANCE":
                badge_color = (0, 140, 255)
                badge_text = "LOW VIGILANCE"
            elif state == "INITIALIZING":
                badge_color = (230, 120, 0)
                badge_text = "CALIBRATING"
            else:
                badge_color = (0, 200, 0)
                badge_text = "ALERT"

            # Badge box
            cv2.rectangle(frame, (10, 10), (160, 40), badge_color, -1)
            cv2.putText(frame, badge_text, (18, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            # Heuristic kinematics line 1
            info_1 = (
                f"EAR: {status.get('ear', '-')} ({status.get('eye_state', '-')}) | "
                f"MAR: {status.get('mar', '-')} | "
                f"PERCLOS: {status.get('perclos', '-')}% | "
                f"Blink: {status.get('blink_rate', '-')}/min"
            )
            cv2.putText(frame, info_1, (175, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)

            # Head-pose angles line 2
            info_2 = (
                f"Head Pose -> Yaw: {status.get('yaw', '-')} deg | "
                f"Pitch: {status.get('pitch', '-')} deg | "
                f"Roll: {status.get('roll', '-')} deg"
            )
            cv2.putText(frame, info_2, (175, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

            # Bottom Banner Content (ML Status)
            ml_status = status.get("ml_status", "UNAVAILABLE")
            ml_model = status.get("ml_model_name", "Random Forest")

            if ml_status == "PREDICTING":
                pred_class = status.get("ml_prediction", "Unknown")
                conf = status.get("ml_confidence", 0.0) * 100.0
                probs = status.get("ml_probabilities") or {}
                p_alert = int(probs.get("Alert", 0.0) * 100)
                p_low = int(probs.get("Low Vigilance", 0.0) * 100)
                p_drowsy = int(probs.get("Drowsy", 0.0) * 100)

                ml_text = (
                    f"ML Model: {ml_model} | PREDICTION: [{pred_class.upper()}] ({conf:.1f}% conf) | "
                    f"Probabilities -> Alert: {p_alert}% | Low Vig: {p_low}% | Drowsy: {p_drowsy}%"
                )
                pred_color = (0, 255, 0) if pred_class == "Alert" else ((0, 160, 255) if pred_class == "Low Vigilance" else (0, 0, 255))
                cv2.putText(frame, ml_text, (15, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, pred_color, 1)

            elif ml_status == "ML_WARMING_UP":
                readiness = status.get("ml_readiness", 0.0)
                warmup_sec = status.get("ml_warmup_seconds", 0.0)
                pct = int(readiness * 100)
                ml_text = f"ML Model: {ml_model} | Status: Warming Up ({warmup_sec:.1f}s / 30.0s, {pct}%)"
                cv2.putText(frame, ml_text, (15, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 220, 255), 1)

                # Progress bar at bottom
                bar_x = 420
                bar_w = 200
                bar_y = h - 30
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 12), (70, 70, 70), -1)
                fill_w = int(bar_w * readiness)
                if fill_w > 0:
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + 12), (0, 220, 255), -1)

            elif ml_status == "UNABLE_TO_ASSESS":
                tq = status.get("tracking_quality", 0.0) * 100.0
                cv2.putText(
                    frame,
                    f"ML Model: {ml_model} | UNABLE TO ASSESS (Tracking {tq:.0f}%)",
                    (15, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 140, 255), 1,
                )

            else:
                cv2.putText(frame, f"ML Model: {ml_model} | Status: Ready to track", (15, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)
