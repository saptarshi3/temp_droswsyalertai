"""DrowsyAlert AI - Web Application (Streamlit).

Real-time driver drowsiness monitoring combining OpenCV + MediaPipe Face Mesh,
SolvePnP 3D head-pose projection, streaming feature aggregation, and unified
machine learning inference (Random Forest baseline & PMTFF v2).

Works with:
  - Laptop / built-in webcam
  - External USB camera
  - Phone camera over WiFi (IP camera stream URL)
  - Sample recorded video files (offline demonstration fallback)

Run with:
    streamlit run app.py
"""

import base64
import os
import tempfile
import time
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np
import streamlit as st

from detector import DriverMonitor
from ml.inference_engine import ModelInferenceEngine

# Audio alert support (Windows winsound, fallback no-op)
try:
    import winsound

    def _beep():
        winsound.Beep(1500, 300)
except ImportError:
    def _beep():
        pass

SAMPLE_VIDEOS = {
    "Participant 01 - Low Vigilance (5.mov)": "dataset/raw/online_dataset/Fold1_part1/01/5.mov",
    "Participant 01 - Alert Baseline (0.mov)": "dataset/raw/online_dataset/Fold1_part1/01/0.mov",
    "Participant 01 - Drowsy State (10.MOV)": "dataset/raw/online_dataset/Fold1_part1/01/10.MOV",
}

st.set_page_config(
    page_title="DrowsyAlert AI — Driver State Monitor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🚗 DrowsyAlert AI — Real-Time Driver Monitoring")
st.caption(
    "Integrated Computer Vision + Machine Learning Platform. "
    "Features live facial mesh tracking, 3D head pose estimation, and 30-second window ML inference."
)

# Initialize Session State
if "cap" not in st.session_state:
    st.session_state.cap = None
    st.session_state.monitor = None
    st.session_state.last_alarm = 0.0
    st.session_state.is_video_file = False
    st.session_state.temp_video_path = None
    st.session_state.active_source = None

MODEL_OPTIONS = {
    "Causal Multi-Scale RF v4 (Primary, 3-Class)": "causal_rf_v4",
    "PMTFF v3 (Causal Neural, 3-Class)": "pmtff_v3",
    "Random Forest (B0 Baseline, 3-Class)": "random_forest",
    "PMTFF v2 (Legacy Neural, 3-Class)": "pmtff_v2",
}

# Sidebar Controls
with st.sidebar:
    st.header("1. Video Source")
    source_choice = st.radio(
        "Select Input Source",
        [
            "Laptop / built-in webcam",
            "External USB camera",
            "Phone / IP camera (URL)",
            "Recorded video file (Upload / Demo)",
        ],
        disabled=st.session_state.cap is not None,
    )

    is_video_file = False
    uploaded_video = None
    if source_choice == "Laptop / built-in webcam":
        source = 0
    elif source_choice == "External USB camera":
        source = st.number_input(
            "Camera index", min_value=0, max_value=10, value=1, step=1,
            disabled=st.session_state.cap is not None,
        )
    elif source_choice == "Phone / IP camera (URL)":
        source = st.text_input(
            "Camera stream URL",
            placeholder="e.g. http://192.168.1.10:8080/video",
            help="Enter the RTSP/HTTP stream URL from an IP camera app (e.g. IP Webcam on Android).",
            disabled=st.session_state.cap is not None,
        )
    else:  # Recorded video file (Upload / Demo)
        is_video_file = True
        available_samples = {k: v for k, v in SAMPLE_VIDEOS.items() if Path(v).exists()}
        uploaded_video = st.file_uploader(
            "Upload a video file",
            type=["mp4", "mov", "avi", "mkv"],
            disabled=st.session_state.cap is not None,
        )
        if uploaded_video is not None:
            source = uploaded_video.name
        elif available_samples:
            video_selection = st.selectbox(
                "Or choose a local sample video",
                list(available_samples.keys()),
                disabled=st.session_state.cap is not None,
            )
            source = available_samples[video_selection]
            st.caption(f"Path: `{source}`")
        else:
            source = st.text_input(
                "Or enter local video file path",
                placeholder="e.g. path/to/driving_clip.mp4",
                disabled=st.session_state.cap is not None,
            )

    st.divider()
    st.header("2. ML Model & Vision Settings")
    model_choice = st.selectbox(
        "Active ML Model",
        list(MODEL_OPTIONS.keys()),
        disabled=st.session_state.cap is not None,
        help="Causal Multi-Scale RF v4 is the primary Phase 4 model; PMTFF v3/v2 and RF B0 are also available.",
    )

    overlay_choice = st.selectbox(
        "Tracking Overlay Mode",
        [
            "Mesh + 3D Pose Axes (Recommended)",
            "Key Facial Contours + 3D Axes",
            "Full Face Mesh (468 points)",
            "Eye Tracking Emphasis",
            "Minimal HUD Only",
        ],
        help="Select visual elements drawn over the live video stream.",
    )

    overlay_map = {
        "Mesh + 3D Pose Axes (Recommended)": "mesh_and_axes",
        "Key Facial Contours + 3D Axes": "key_landmarks",
        "Full Face Mesh (468 points)": "full_mesh",
        "Eye Tracking Emphasis": "eye_emphasis",
        "Minimal HUD Only": "minimal",
    }

    sound_alerts = st.checkbox("Enable sound alarm (Windows only)", value=True)

    st.divider()
    st.header("3. Monitor Controls")
    running = st.session_state.cap is not None
    start_clicked = st.button("▶ Start Monitoring", disabled=running, use_container_width=True, type="primary")
    stop_clicked = st.button("⏹ Stop Monitoring", disabled=not running, use_container_width=True)

# Main Dashboard Layout
video_col, metrics_col = st.columns([7, 5])

with video_col:
    st.subheader("Live Annotated Camera Stream")
    frame_placeholder = st.empty()

with metrics_col:
    st.subheader("Operational Status & Telemetry")
    alert_placeholder = st.empty()
    heuristic_metrics_placeholder = st.empty()
    st.divider()
    st.subheader("Machine Learning Prediction (30s Window)")
    ml_status_placeholder = st.empty()
    ml_metrics_placeholder = st.empty()

def _cleanup_session():
    """Release video capture, close DriverMonitor, and delete any uploaded temp video."""
    if st.session_state.monitor is not None:
        st.session_state.monitor.close()
        st.session_state.monitor = None
    if st.session_state.cap is not None:
        st.session_state.cap.release()
        st.session_state.cap = None
    if st.session_state.temp_video_path:
        try:
            Path(st.session_state.temp_video_path).unlink(missing_ok=True)
        except OSError:
            pass
        st.session_state.temp_video_path = None
    st.session_state.active_source = None


# Handle Stop Request
if stop_clicked and st.session_state.cap is not None:
    _cleanup_session()
    st.rerun()

# Handle Start Request
if start_clicked:
    active_source = source
    temp_path = None
    if uploaded_video is not None:
        suffix = Path(uploaded_video.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_video.read())
            temp_path = tmp.name
        active_source = temp_path

    if active_source in (None, ""):
        st.error("Please provide a valid camera source or video file.")
    else:
        m_type = MODEL_OPTIONS.get(model_choice, "causal_rf_v4")
        try:
            inference_engine = ModelInferenceEngine(model_type=m_type)
        except Exception as e:
            st.warning(f"Could not load {model_choice} ({e}). Starting with heuristics only.")
            inference_engine = None

        cap = cv2.VideoCapture(active_source)
        if not cap.isOpened():
            if temp_path:
                Path(temp_path).unlink(missing_ok=True)
            st.error(f"Could not open camera or video source: {active_source}")
        else:
            st.session_state.cap = cap
            st.session_state.is_video_file = is_video_file
            st.session_state.temp_video_path = temp_path
            st.session_state.active_source = active_source
            st.session_state.monitor = DriverMonitor(
                inference_engine=inference_engine,
                overlay_mode=overlay_map.get(overlay_choice, "mesh_and_axes"),
                show_hud=True,
            )
            st.rerun()

# Continuous Processing Loop
if st.session_state.cap is not None:
    cap = st.session_state.cap
    monitor = st.session_state.monitor
    is_vid = st.session_state.is_video_file
    active_src = st.session_state.active_source

    frames_this_batch = 0
    # Process frames in batches of 45 to keep the UI interactive and responsive to the Stop button
    while frames_this_batch < 45:
        ok, frame = cap.read()
        if not ok or frame is None:
            if is_vid:
                # Loop video file for continuous demonstration
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
                if not ok or frame is None:
                    st.warning("Video playback ended.")
                    _cleanup_session()
                    break
            else:
                st.warning("Camera disconnected or lost feed.")
                _cleanup_session()
                break

        # Mirror front-facing live webcams only; do not mirror recorded video or network cameras
        if not is_vid and isinstance(active_src, int):
            frame = cv2.flip(frame, 1)

        # Process frame through DriverMonitor
        annotated, status = monitor.process(frame)

        # 1. Update Video Display via inline base64 JPEG (avoids Streamlit MediaFileManager 404/eviction on rapid updates)
        if annotated is not None and isinstance(annotated, np.ndarray) and annotated.size > 0:
            ok_enc, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok_enc:
                b64_img = base64.b64encode(buf.tobytes()).decode("ascii")
                frame_placeholder.markdown(
                    f'<img src="data:image/jpeg;base64,{b64_img}" style="width:100%; border-radius:8px;" alt="Live Annotated Camera Stream" />',
                    unsafe_allow_html=True,
                )

        # 2. Render Heuristic Telemetry
        now = time.time()
        with heuristic_metrics_placeholder.container():
            h_cols = st.columns(3)
            h_cols[0].metric("Heuristic State", status.get("heuristic_status", "-"))
            h_cols[1].metric("Eye Status", f"{status.get('eye_state', '-')} (EAR {status.get('ear', '-')})")
            h_cols[2].metric("Mouth Aperture", f"MAR {status.get('mar', '-')}")

            h_cols2 = st.columns(3)
            h_cols2[0].metric("Blink Rate", f"{status.get('blink_rate', 0.0)}/min")
            h_cols2[1].metric("PERCLOS", f"{status.get('perclos', 0.0)}%")
            yaw, pitch, roll = status.get("yaw"), status.get("pitch"), status.get("roll")
            h_cols2[2].metric("Head Yaw/Pitch/Roll", f"{yaw}° / {pitch}° / {roll}°" if yaw is not None else "-")

        # 3. Render ML Model Telemetry
        ml_stat = status.get("ml_status", "UNAVAILABLE")
        with ml_status_placeholder.container():
            if ml_stat == "PREDICTING":
                pred = status.get("ml_prediction", "Unknown")
                conf = status.get("ml_confidence", 0.0) * 100.0
                st.success(f"**ML Prediction:** **{pred.upper()}** ({conf:.1f}% confidence)")
                st.caption(f"Active Model: {status.get('ml_model_name', 'Random Forest')}")

                probs = status.get("ml_probabilities") or {}
                m_cols = st.columns(3)
                m_cols[0].metric("Alert Probability", f"{int(probs.get('Alert', 0.0) * 100)}%")
                m_cols[1].metric("Low Vig Probability", f"{int(probs.get('Low Vigilance', 0.0) * 100)}%")
                m_cols[2].metric("Drowsy Probability", f"{int(probs.get('Drowsy', 0.0) * 100)}%")

            elif ml_stat == "ML_WARMING_UP":
                readiness = float(status.get("ml_readiness", 0.0))
                warmup_sec = float(status.get("ml_warmup_seconds", 0.0))
                st.info(f"⏳ **ML Model Warming Up:** Accumulating complete 30-second temporal feature window.")
                st.progress(readiness, text=f"Window Progress: {warmup_sec:.1f}s / 30.0s ({int(readiness * 100)}%)")
                st.caption(f"Model `{status.get('ml_model_name')}` requires an uncorrupted 30s window to match training conditions.")
            elif ml_stat == "UNABLE_TO_ASSESS":
                tq = float(status.get("tracking_quality", 0.0)) * 100.0
                st.warning(f"⚠️ **Unable to Assess:** Tracking quality ({tq:.0f}%) is below the reliability threshold.")
                st.caption(f"Active Model: {status.get('ml_model_name', 'Unknown')}")
            else:
                st.caption("ML inference engine is currently unattached.")

        # 4. Sound Alarm & Banner Alerts
        if status.get("drowsy_alert"):
            alert_placeholder.error("🚨 **DROWSINESS DETECTED** — Prolonged eye closure! Wake up!")
            if sound_alerts and now - st.session_state.last_alarm > 1.5:
                _beep()
                st.session_state.last_alarm = now
        elif status.get("impairment_warning"):
            alert_placeholder.warning("⚠️ **POSSIBLE IMPAIRMENT** — Low blink rate + head instability.")
            if sound_alerts and now - st.session_state.last_alarm > 3.0:
                _beep()
                st.session_state.last_alarm = now
        elif status.get("fatigue_warning"):
            alert_placeholder.info("😴 **FATIGUE WARNING** — High PERCLOS or frequent yawning. Take a rest.")
        elif status.get("calibrating"):
            alert_placeholder.info("⏳ **Calibrating baseline...** Look normally at camera for a few seconds.")
        elif not status.get("face_found"):
            alert_placeholder.warning("⚠️ **No face detected** — Adjust position or lighting.")
        else:
            alert_placeholder.success("✅ **Driver Attentive** — Normal vigilance.")

        frames_this_batch += 1

    # Keep loop running smoothly in Streamlit
    if st.session_state.cap is not None:
        st.rerun()
else:
    st.info("👈 Select a camera source or upload a recorded video in the sidebar, then click **Start Monitoring**.")
