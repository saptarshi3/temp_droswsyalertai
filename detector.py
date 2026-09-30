"""Core computer-vision engine for DrowsyAlert AI.

Combines two ideas from two open-source projects into a single,
dependency-light detector built on MediaPipe Face Mesh (no dlib /
shape-predictor download needed):

  1. Drowsiness detection (EAR + PERCLOS + yawning)
     - inspired by akshaybahadur21/Drowsiness_Detection
  2. Behavioural impairment / "drunk driver" heuristic
     (blink-rate anomaly + head-sway instability)
     - inspired by atharvakarval-dev/GuardianDrive-AI

This module is UI-agnostic: `cli.py` (plain OpenCV window) and
`app.py` (Streamlit web page) both drive it the same way:

    monitor = DriverMonitor()
    annotated_frame, status = monitor.process(frame)

`status` is a plain dict, cheap to display or log.

Disclaimer: the "impairment" signal is a behavioural heuristic
(staring / low blink rate + unstable head posture), NOT a medical or
legal intoxication test. Treat it as an extra safety nudge, not proof.
"""

import time
from collections import deque

import cv2
import numpy as np
import mediapipe as mp

# ---------------------------------------------------------------- #
# Landmark index groups (MediaPipe Face Mesh, 468/478 points)
# ---------------------------------------------------------------- #
# order: [outer-corner, top, top, inner-corner, bottom, bottom]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = {"top": 13, "bottom": 14, "left": 61, "right": 291}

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
    return (_dist(p2, p6) + _dist(p3, p5)) / (2.0 * _dist(p1, p4))


def _mouth_aspect_ratio(points):
    top, bottom = points[MOUTH["top"]], points[MOUTH["bottom"]]
    left, right = points[MOUTH["left"]], points[MOUTH["right"]]
    return _dist(top, bottom) / _dist(left, right)


class DriverMonitor:
    """Stateful per-video-stream monitor. Call `process(frame)` per frame."""

    def __init__(self,
                 calibration_seconds=3.0,
                 ear_consec_frames=15,
                 perclos_window_s=60,
                 sway_window_s=20,
                 blink_low_rate_thresh=5,
                 sway_std_thresh=4.5,
                 mar_thresh=0.6,
                 impairment_min_observation_s=30):
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)

        self.ear_consec_frames = ear_consec_frames
        self.perclos_window_s = perclos_window_s
        self.sway_window_s = sway_window_s
        self.blink_low_rate_thresh = blink_low_rate_thresh
        self.sway_std_thresh = sway_std_thresh
        self.mar_thresh = mar_thresh
        self.calibration_seconds = calibration_seconds
        # Impairment (blink-rate / sway) checks need a real observation
        # window - otherwise "0 blinks" just means "not enough time has
        # passed yet", not an actual staring/fixation anomaly.
        self.impairment_min_observation_s = impairment_min_observation_s

        self._start_time = time.time()
        self._calibrated = False
        self._calibrated_at = None
        self._calib_values = []
        self.ear_thresh = 0.21  # sane fallback until calibration finishes

        self._ear_hist = deque()      # (t, ear)
        self._pose_hist = deque()     # (t, yaw, pitch)
        self._blink_times = deque()   # timestamps of completed blinks
        self._yawn_times = deque()    # timestamps of yawns

        self._below_thresh_frames = 0
        self._eye_closed_prev = False
        self._mouth_open_prev = False

        self.last_status = {}

    # ------------------------------------------------------------ #
    def process(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        status = {
            "face_found": False,
            "calibrating": not self._calibrated,
            "ear": None, "mar": None,
            "yaw": None, "pitch": None,
            "blink_rate": 0.0, "perclos": 0.0,
            "drowsy_alert": False, "fatigue_warning": False,
            "impairment_warning": False,
            "message": "",
        }

        if not results.multi_face_landmarks:
            status["message"] = "No face detected"
            self.last_status = status
            return frame, status

        status["face_found"] = True
        lm = results.multi_face_landmarks[0].landmark
        points = [(p.x * w, p.y * h) for p in lm]

        ear = (_eye_aspect_ratio(points, RIGHT_EYE) +
               _eye_aspect_ratio(points, LEFT_EYE)) / 2.0
        mar = _mouth_aspect_ratio(points)
        yaw, pitch = self._head_pose(points, w, h)
        now = time.time()

        # ---- Calibration phase (learn this driver's open-eye EAR) --- #
        if not self._calibrated:
            self._calib_values.append(ear)
            if now - self._start_time >= self.calibration_seconds:
                baseline = float(np.mean(self._calib_values))
                self.ear_thresh = max(0.15, baseline * 0.75)
                self._calibrated = True
                self._calibrated_at = now
            status["ear"] = round(ear, 3)
            status["message"] = "Calibrating..."
            self._draw(frame, points, status)
            self.last_status = status
            return frame, status

        # ---- Update rolling histories -------------------------- #
        self._ear_hist.append((now, ear))
        self._pose_hist.append((now, yaw, pitch))
        self._trim_tuples(self._ear_hist, self.perclos_window_s)
        self._trim_tuples(self._pose_hist, self.sway_window_s)
        self._trim_scalars(self._blink_times, self.perclos_window_s)
        self._trim_scalars(self._yawn_times, 300)

        eye_closed = ear < self.ear_thresh
        if eye_closed:
            self._below_thresh_frames += 1
        else:
            if self._eye_closed_prev and self._below_thresh_frames >= 2:
                self._blink_times.append(now)
            self._below_thresh_frames = 0
        self._eye_closed_prev = eye_closed

        drowsy_alert = self._below_thresh_frames >= self.ear_consec_frames

        mouth_open = mar > self.mar_thresh
        if mouth_open and not self._mouth_open_prev:
            self._yawn_times.append(now)
        self._mouth_open_prev = mouth_open

        perclos = self._perclos()
        blink_rate = self._blink_rate()
        sway_std = self._sway_std()
        yawns_recent = len(self._yawn_times)

        fatigue_warning = (perclos > 0.15) or (yawns_recent >= 3)

        # Require a real, sufficiently long observation window before
        # judging blink-rate/sway as "abnormal" - a few quiet seconds
        # with zero blinks is normal, not a sign of impairment.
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

        status.update({
            "ear": round(ear, 3), "mar": round(mar, 3),
            "yaw": round(yaw, 1), "pitch": round(pitch, 1),
            "blink_rate": round(blink_rate, 1),
            "perclos": round(perclos * 100, 1),
            "drowsy_alert": drowsy_alert,
            "fatigue_warning": fatigue_warning,
            "impairment_warning": impairment_warning,
        })

        if drowsy_alert:
            status["message"] = "DROWSINESS DETECTED - EYES CLOSED!"
        elif impairment_warning:
            status["message"] = "POSSIBLE IMPAIRMENT - low blink rate + head sway"
        elif fatigue_warning:
            status["message"] = "FATIGUE BUILDING - consider a break"
        else:
            status["message"] = "Driver appears alert"

        self._draw(frame, points, status)
        self.last_status = status
        return frame, status

    # ------------------------------------------------------------ #
    def _head_pose(self, points, w, h):
        image_pts = np.array([points[i] for i in POSE_LANDMARKS], dtype=np.float64)
        focal_length = w
        camera_matrix = np.array([
            [focal_length, 0, w / 2],
            [0, focal_length, h / 2],
            [0, 0, 1],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1))

        # SQPNP is much less prone to the 180-degree "flip" ambiguity that
        # SOLVEPNP_ITERATIVE can fall into with this small 6-point set,
        # especially for near-frontal driver-facing-camera poses.
        ok, rvec, _ = cv2.solvePnP(FACE_3D_MODEL, image_pts, camera_matrix,
                                    dist_coeffs, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return 0.0, 0.0

        rmat, _ = cv2.Rodrigues(rvec)
        sy = np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
        pitch = np.degrees(np.arctan2(-rmat[2, 0], sy))
        yaw = np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0]))
        return float(yaw), float(pitch)

    def _perclos(self):
        if not self._ear_hist:
            return 0.0
        closed = sum(1 for _, e in self._ear_hist if e < self.ear_thresh)
        return closed / len(self._ear_hist)

    def _blink_rate(self):
        """Blinks per minute, extrapolated from the trimmed history window."""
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
    def _draw(self, frame, points, status):
        for i in RIGHT_EYE + LEFT_EYE:
            cv2.circle(frame, (int(points[i][0]), int(points[i][1])), 1, (0, 255, 0), -1)

        y = 26

        def line(text, color=(255, 255, 255)):
            nonlocal y
            cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            y += 24

        if status.get("calibrating"):
            line("Calibrating... look at the camera normally", (0, 255, 255))
            return

        line(f"EAR: {status['ear']}  MAR: {status['mar']}")
        line(f"Blink rate: {status['blink_rate']}/min  PERCLOS: {status['perclos']}%")
        line(f"Yaw: {status['yaw']}  Pitch: {status['pitch']}")

        if status["drowsy_alert"]:
            line("!!! DROWSINESS ALERT !!!", (0, 0, 255))
        elif status["impairment_warning"]:
            line("!!! POSSIBLE IMPAIRMENT !!!", (0, 140, 255))
        elif status["fatigue_warning"]:
            line("Fatigue building - take a break", (0, 255, 255))
        else:
            line("Status: alert", (0, 255, 0))
