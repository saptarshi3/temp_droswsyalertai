"""DrowsyAlert AI - Standalone CLI Runner.

Provides low-latency command-line execution for webcams, video files, and IP camera streams.
Displays full real-time computer vision tracking overlays, 3D head-pose projection,
and live ML predictions directly inside the OpenCV window.

Usage:
    python cli.py
    python cli.py --source 0
    python cli.py --source "dataset/raw/online_dataset/Fold1_part1/01/5.mov"
    python cli.py --source "http://192.168.1.10:8080/video" --model pmtff_v2

Press 'q' to quit.
"""

import argparse
import time
from pathlib import Path
from typing import Optional, Union

import cv2

from detector import DriverMonitor
from ml.inference_engine import ModelInferenceEngine

try:
    import winsound

    def _beep():
        winsound.Beep(1500, 300)
except ImportError:  # non-Windows fallback
    def _beep():
        print("\a", end="", flush=True)


def _parse_source(value: str) -> Union[int, str]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def main():
    parser = argparse.ArgumentParser(description="DrowsyAlert AI - CLI Runner")
    parser.add_argument(
        "--source", default="0",
        help="Camera index (0 = webcam, 1 = external), video file path, or IP camera URL",
    )
    parser.add_argument(
        "--model", choices=["causal_rf_v4", "pmtff_v3", "random_forest", "pmtff_v2"], default="causal_rf_v4",
        help="Active ML model for 30-second window inference (default: causal_rf_v4)",
    )
    parser.add_argument(
        "--overlay", choices=["mesh_and_axes", "key_landmarks", "full_mesh", "eye_emphasis", "minimal"],
        default="mesh_and_axes",
        help="Visual tracking overlay mode (default: mesh_and_axes)",
    )
    parser.add_argument(
        "--max-frames", type=int, default=None,
        help="Optional maximum number of frames to process before exiting",
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="Run without displaying cv2.imshow GUI window",
    )
    args = parser.parse_args()

    source = _parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera or video source: {args.source}")

    # Initialize ModelInferenceEngine
    try:
        engine = ModelInferenceEngine(model_type=args.model)
        print(f"Loaded ML Engine: {engine.model_name}")
    except Exception as e:
        print(f"Warning: Could not load ML model '{args.model}' ({e}). Running heuristics only.")
        engine = None

    monitor = DriverMonitor(
        inference_engine=engine,
        overlay_mode=args.overlay,
        show_hud=True,
    )

    last_alarm = 0.0
    frame_count = 0
    is_live_cam = isinstance(source, int)

    print("DrowsyAlert AI initialized. Press 'q' in the video window to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("End of stream or lost camera feed.")
                break

            frame_count += 1
            if is_live_cam:
                frame = cv2.flip(frame, 1)

            annotated, status = monitor.process(frame)

            now = time.time()
            if status.get("drowsy_alert") and now - last_alarm > 1.0:
                _beep()
                last_alarm = now
            elif status.get("impairment_warning") and now - last_alarm > 2.5:
                _beep()
                last_alarm = now

            if not args.headless:
                cv2.imshow("DrowsyAlert AI — Driver Monitor", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if args.max_frames is not None and frame_count >= args.max_frames:
                print(f"Reached max frames limit ({args.max_frames}). Exiting.")
                break
    finally:
        monitor.close()
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
        print(f"Processed {frame_count} frames. Resources released cleanly.")


if __name__ == "__main__":
    main()
