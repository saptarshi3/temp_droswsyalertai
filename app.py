"""DrowsyAlert AI - web page version (Streamlit).

Same detection engine as cli.py, shown as a simple webpage with live
metrics. Works with:
  - Laptop / built-in webcam
  - External USB camera (pick its index)
  - Phone camera over WiFi (paste an IP-camera stream URL, e.g. from the
    free "IP Webcam" Android app or "EpocCam" iOS app)

Run with:
    streamlit run app.py
"""

import time

import cv2
import streamlit as st

from detector import DriverMonitor

try:
    import winsound

    def _beep():
        winsound.Beep(1500, 300)
except ImportError:  # non-Windows fallback: no-op
    def _beep():
        pass


st.set_page_config(page_title="DrowsyAlert AI", page_icon="🚗", layout="wide")
st.title("🚗 DrowsyAlert AI")
st.caption(
    "Combined drowsiness + impairment monitor. All processing happens "
    "on this machine — no video is uploaded or stored."
)

if "cap" not in st.session_state:
    st.session_state.cap = None
    st.session_state.monitor = None
    st.session_state.last_alarm = 0.0

with st.sidebar:
    st.header("Camera source")
    source_choice = st.radio(
        "Camera",
        ["Laptop / built-in webcam", "External USB camera", "Phone / IP camera (URL)"],
        disabled=st.session_state.cap is not None,
    )
    if source_choice == "Laptop / built-in webcam":
        source = 0
    elif source_choice == "External USB camera":
        source = st.number_input(
            "Camera index", min_value=0, max_value=10, value=1, step=1,
            disabled=st.session_state.cap is not None,
        )
    else:
        source = st.text_input(
            "Camera stream URL",
            placeholder="e.g. http://192.168.1.10:8080/video",
            help="Use an app like 'IP Webcam' (Android) or 'EpocCam' (iOS) "
                 "to turn your phone into a network camera on the same WiFi, "
                 "then paste its stream URL here.",
            disabled=st.session_state.cap is not None,
        )

    st.divider()
    sound_alerts = st.checkbox("Enable sound alarm (Windows only)", value=True)
    st.divider()
    running = st.session_state.cap is not None
    start_clicked = st.button("Start monitoring", disabled=running, use_container_width=True)
    stop_clicked = st.button("Stop", disabled=not running, use_container_width=True)

    st.divider()
    st.markdown(
        "**Note:** the impairment signal is a behavioural heuristic "
        "(low blink rate + unstable head posture), not a medical or "
        "legal intoxication test."
    )

frame_placeholder = st.empty()
metrics_placeholder = st.empty()
alert_placeholder = st.empty()

if stop_clicked and st.session_state.cap is not None:
    st.session_state.cap.release()
    st.session_state.cap = None
    st.session_state.monitor = None

if start_clicked:
    if source in (None, ""):
        st.error("Please provide a valid camera source.")
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            st.error(f"Could not open camera source: {source}")
        else:
            st.session_state.cap = cap
            st.session_state.monitor = DriverMonitor()

if st.session_state.cap is not None:
    cap = st.session_state.cap
    monitor = st.session_state.monitor

    # Run a short bounded batch of frames per script pass, then rerun.
    # This keeps the video feeling live while still letting Streamlit
    # process the Stop button between batches.
    frames_this_batch = 0
    while frames_this_batch < 60:
        ok, frame = cap.read()
        if not ok:
            st.warning("Lost camera feed.")
            st.session_state.cap.release()
            st.session_state.cap = None
            break

        frame = cv2.flip(frame, 1)
        annotated, status = monitor.process(frame)
        frame_placeholder.image(
            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            channels="RGB", use_container_width=True,
        )

        cols = metrics_placeholder.columns(4)
        cols[0].metric("EAR", status.get("ear") if status.get("ear") is not None else "-")
        cols[1].metric("Blink rate /min", status.get("blink_rate", "-"))
        cols[2].metric("PERCLOS %", status.get("perclos", "-"))
        yaw, pitch = status.get("yaw"), status.get("pitch")
        cols[3].metric("Head yaw/pitch", f"{yaw}° / {pitch}°" if yaw is not None else "-")

        now = time.time()
        if status.get("drowsy_alert"):
            alert_placeholder.error("🚨 DROWSINESS DETECTED — Eyes closed! Wake up!")
            if sound_alerts and now - st.session_state.last_alarm > 1.5:
                _beep()
                st.session_state.last_alarm = now
        elif status.get("impairment_warning"):
            alert_placeholder.warning(
                "⚠️ POSSIBLE IMPAIRMENT — low blink rate + unstable head "
                "posture detected. Consider pulling over."
            )
            if sound_alerts and now - st.session_state.last_alarm > 3:
                _beep()
                st.session_state.last_alarm = now
        elif status.get("fatigue_warning"):
            alert_placeholder.info("😴 Fatigue building — consider taking a break.")
        elif status.get("calibrating"):
            alert_placeholder.info("Calibrating... look at the camera normally for a few seconds.")
        elif not status.get("face_found"):
            alert_placeholder.warning("No face detected — make sure your face is visible.")
        else:
            alert_placeholder.success("✅ Driver appears alert.")

        frames_this_batch += 1

    if st.session_state.cap is not None:
        st.rerun()
else:
    st.info("Choose a camera source in the sidebar, then click **Start monitoring**.")
