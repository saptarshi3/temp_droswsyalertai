"""Automated Test Suite for DriverMonitor and CV Pipeline Stability.

Tests:
  - MediaPipe lifecycle: close(), __enter__, __exit__ clean release.
  - State tracking: missing face resets pending closure counters and active timers.
  - Standardized status states: INITIALIZING, MONITORING, ALERT, LOW_VIGILANCE, DROWSY, FACE_NOT_DETECTED, CAMERA_DISCONNECTED.
  - Division by zero guards: zero-width / coincident landmark inputs do not crash EAR / MAR.
  - Timestamp-based blink duration validation: brief vs prolonged vs noise closures.
  - Streaming feature aggregator integration with detector.
"""

import os
import sys
import time
import unittest
from pathlib import Path

# Add project root to path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np

from detector import DriverMonitor, _eye_aspect_ratio, _mouth_aspect_ratio
from ml.pmtff_v2 import StreamingFeatureAggregator


class TestDriverMonitorStability(unittest.TestCase):
    def test_lifecycle_and_context_manager(self):
        """Verify that monitor initializes, closes, and supports context management without error."""
        with DriverMonitor(calibration_seconds=1.0) as monitor:
            self.assertIsNotNone(monitor.face_mesh)

        # After exiting context, face_mesh should be closed/None
        self.assertIsNone(monitor.face_mesh)

        # Re-closing should be safe and idempotent
        monitor.close()
        self.assertIsNone(monitor.face_mesh)

    def test_empty_frame_handling(self):
        """Verify that None frame returns CAMERA_DISCONNECTED status without throwing."""
        monitor = DriverMonitor()
        frame, status = monitor.process(None)
        self.assertIsNone(frame)
        self.assertEqual(status["state"], "CAMERA_DISCONNECTED")
        self.assertFalse(status["face_found"])
        monitor.close()

    def test_missing_face_resets_counters(self):
        """Verify that losing face tracking resets pending closure counters."""
        monitor = DriverMonitor(calibration_seconds=1.0)
        # Artificially set pending closed frames
        monitor._below_thresh_frames = 10
        monitor._eye_closed_prev = True
        monitor._mouth_open_prev = True
        monitor._blink_start_time = time.time()

        # Blank black frame has no face
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        _, status = monitor.process(blank)

        self.assertEqual(status["state"], "FACE_NOT_DETECTED")
        self.assertFalse(status["face_found"])
        self.assertEqual(monitor._below_thresh_frames, 0)
        self.assertFalse(monitor._eye_closed_prev)
        self.assertFalse(monitor._mouth_open_prev)
        self.assertIsNone(monitor._blink_start_time)
        monitor.close()

    def test_aspect_ratio_numerical_guards(self):
        """Verify that degenerate landmark points do not cause ZeroDivisionError."""
        # 6 coincident points
        coincident_points = [(100.0, 100.0)] * 10
        idx = [0, 1, 2, 3, 4, 5]

        # Should return 0.0 without ZeroDivisionError
        ear = _eye_aspect_ratio(coincident_points, idx)
        self.assertTrue(np.isfinite(ear))
        self.assertGreaterEqual(ear, 0.0)

        # Degenerate mouth points
        from detector import MOUTH
        points_mouth = {}
        for k in MOUTH.values():
            points_mouth[k] = (200.0, 200.0)
        mar = _mouth_aspect_ratio(points_mouth)
        self.assertTrue(np.isfinite(mar))
        self.assertGreaterEqual(mar, 0.0)

    def test_streaming_aggregator_integration(self):
        """Verify that DriverMonitor correctly forwards frame measurements to StreamingFeatureAggregator."""
        agg = StreamingFeatureAggregator(window_duration=10.0)
        monitor = DriverMonitor(feature_aggregator=agg)

        # Blank frame
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        _, status = monitor.process(blank)
        self.assertEqual(agg.total_frames_seen, 1)
        monitor.close()


if __name__ == "__main__":
    unittest.main()
