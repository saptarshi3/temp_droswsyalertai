# 🚗 DrowsyAlert AI

A single, low-effort app that combines two ideas from two open-source
projects into one driver-safety monitor:

1. **Drowsiness detection** (eye-closure / EAR + PERCLOS + yawning) —
   inspired by [`akshaybahadur21/Drowsiness_Detection`](https://github.com/akshaybahadur21/Drowsiness_Detection).
2. **Impairment ("drunk driver") heuristic** (blink-rate anomaly +
   head-sway instability) — inspired by
   [`atharvakarval-dev/GuardianDrive-AI`](https://github.com/atharvakarval-dev/GuardianDrive-AI).

Both are re-implemented from scratch on **MediaPipe Face Mesh** instead
of dlib, so there's no `shape_predictor_68_face_landmarks.dat` to
download and no dlib build step (dlib is notoriously painful to
install on Windows) — just `pip install` and run.

Everything runs **locally**; no video is uploaded or stored anywhere.

## How it works

| Signal | How it's computed | Used for |
|---|---|---|
| EAR (Eye Aspect Ratio) | Geometry of 6 eye landmarks per eye | Drowsiness (eyes closing) |
| PERCLOS | % of recent frames with eyes closed | Fatigue trend |
| MAR (Mouth Aspect Ratio) | Mouth landmark geometry | Yawn detection |
| Blink rate | Blinks per minute (sliding window) | Impairment (staring/fixation = abnormally low blink rate) |
| Head yaw/pitch | `solvePnP` head-pose estimation | Impairment (swaying / unstable head posture) |

On startup the app **calibrates for ~3 seconds** — look at the camera
normally with your eyes open — to learn *your* baseline eye shape, so
the drowsiness threshold adapts to your face instead of using one
fixed number for everyone.

> ⚠️ **Disclaimer:** the impairment signal is a behavioural heuristic,
> not a medical or legal intoxication test (no camera can measure
> BAC). Treat both alerts as a safety nudge, not proof.

## Files

- `detector.py` — shared CV + ML detection engine (`DriverMonitor`) with MediaPipe Face Mesh, iris tracking, `solvePnP` 3D head-pose axis projection, HUD overlays, and 30-second streaming ML inference.
- `ml/inference_engine.py` — unified `ModelInferenceEngine` supporting the Random Forest baseline and PMTFF v2 models.
- `ml/pmtff_v2/` — streaming 30-second feature aggregator, multi-scale dynamics extractor, cohort normalizer, temporal stabilizer, and PMTFF v2 model.
- `cli.py` — CLI runner with `--source`, `--model`, `--overlay`, `--max-frames`, and `--headless` options.
- `app.py` — Streamlit web dashboard with camera/demo-video picker, live annotated video stream, model & overlay selectors, and separate heuristic vs. ML telemetry.
- `tests/` — unit and integration tests (`test_detector_stability.py`, `test_inference_engine.py`, `test_pmtff_v2.py`).

## Installation

```bash
cd DrowsyAlert-AI
python -m venv .venv
# source .venv/bin/activate   # Mac/Linux
# .venv\Scripts\activate      # Windows

pip install -r requirements.txt
```

> MediaPipe wheels are available for Python 3.9–3.11 on Windows. If
> `pip install mediapipe` fails, install a Python 3.10/3.11
> environment and try again.

## Usage

### Option A — plain script (least effort)

```bash
python cli.py                                     # laptop / built-in webcam
python cli.py --source 1                          # external USB camera
python cli.py --source "http://192.168.1.10:8080/video"   # phone camera
```

Press `q` in the video window to quit.

### Option B — web page

```bash
streamlit run app.py
```

This opens a page in your browser with a sidebar to pick the camera
source, a **Start monitoring** button, live video with overlays, and
metric cards (EAR, blink rate, PERCLOS, head yaw/pitch).

## Using your phone as the camera

Both `cli.py` and `app.py` accept any source OpenCV can open — including
a network stream from your phone. This avoids needing a browser-based
webcam permission flow on the phone itself:

1. Connect your phone and laptop to the **same WiFi network**.
2. Install a free IP-camera app:
   - Android: **IP Webcam**
   - iOS: **EpocCam** or **DroidCam**
3. Start the app on your phone; it will show a URL like
   `http://192.168.1.10:8080/video`.
4. Pass that URL as `--source` (CLI) or paste it into the "Phone / IP
   camera (URL)" field (web page).

## Using an external USB camera

Just try increasing indices (`--source 1`, `--source 2`, ...) — index
`0` is usually the built-in webcam, and externally-attached cameras
typically show up at `1` or higher.

## Tuning

All thresholds are constructor arguments on `DriverMonitor` in
`detector.py`, e.g.:

```python
DriverMonitor(
    ear_consec_frames=15,       # consecutive "closed-eye" frames before alarm
    perclos_window_s=60,        # window for PERCLOS / blink-rate calculations
    sway_window_s=20,           # window for head-sway std-dev
    blink_low_rate_thresh=5,    # blinks/min below this = "staring"
    sway_std_thresh=4.5,        # degrees of yaw+pitch std-dev = "swaying"
    mar_thresh=0.6,             # mouth-open ratio that counts as a yawn
)
```

Tune `ear_consec_frames` and `sway_std_thresh` first if you get too
many/few alerts for your camera and lighting.

## Credits

- Drowsiness EAR concept: Akshay Bahadur — `Drowsiness_Detection`.
- Drunk-driver heuristic concept (blink rate + head stability + gaze
  fixation fusion): Atharva Karval — `GuardianDrive-AI`.
- This project re-implements both ideas independently on top of
  MediaPipe/OpenCV; no code was copied from either repository.
