"""DrowsyAlert AI - standalone CLI runner (no browser needed).

Works with:
  - Laptop / built-in webcam    -> --source 0   (default)
  - External USB camera         -> --source 1   (or 2, 3, ...)
  - Phone camera (over WiFi)    -> --source "http://<phone-ip>:8080/video"
    (use a free app such as "IP Webcam" (Android) or "EpocCam" (iOS) to turn
    your phone into a network camera, then paste the stream URL it gives you)

Usage:
    python cli.py
    python cli.py --source 1
    python cli.py --source "http://192.168.1.10:8080/video"

Press 'q' to quit.
"""

import argparse
import time

import cv2

from detector import DriverMonitor

try:
    import winsound

    def _beep():
        winsound.Beep(1500, 300)
except ImportError:  # non-Windows fallback
    def _beep():
        print("\a", end="", flush=True)


def _parse_source(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def main():
    parser = argparse.ArgumentParser(description="DrowsyAlert AI - CLI")
    parser.add_argument(
        "--source", default=0,
        help="Camera index (0 = default webcam, 1 = external camera), "
             "or a phone IP-camera stream URL",
    )
    args = parser.parse_args()

    cap = cv2.VideoCapture(_parse_source(args.source))
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera source: {args.source}")

    monitor = DriverMonitor()
    last_alarm = 0.0

    print("Calibrating... look at the camera normally. Press 'q' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Lost camera feed.")
            break

        frame = cv2.flip(frame, 1)
        annotated, status = monitor.process(frame)

        now = time.time()
        if status.get("drowsy_alert") and now - last_alarm > 1.0:
            _beep()
            last_alarm = now
        elif status.get("impairment_warning") and now - last_alarm > 2.5:
            _beep()
            last_alarm = now

        cv2.imshow("DrowsyAlert AI", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
