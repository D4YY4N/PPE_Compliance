"""
dashboard.py  —  Deliverable 2: local Streamlit dashboard for the PPE pipeline.

Runs only on this computer (http://localhost:8501); no video leaves the machine.
It plays a site video through the same pipeline as run_pipeline.py and shows:
  * live view (faces blurred) sized so portrait and landscape video fit,
  * live counts: speed vs the 10 fps target, people, compliant, missing PPE,
  * a live chart of people in view vs people missing PPE,
  * an alert feed (time, camera, zone, track ID, type, blurred snapshot) + pop-ups,
  * an end-of-run summary, false-alarm review and a CSV download.

Only alert records (CSV) and blurred snapshots are stored, in
results/dashboard/<session>/ . Raw frames are never written to disk.

Start it with:
    .venv\\Scripts\\streamlit run src\\dashboard.py
Stop: the Stop button on the page; close: Ctrl+C in the terminal.

Compatible with Python 3.11+.
"""

import os
import re
import sys
import glob
import json
import time
import datetime as dt

import cv2
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppe_core import PPEPipeline, load_model, model_imgsz   # noqa: E402
from violation import load_zone_polygon                     # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_DIR = os.path.join(PROJECT_ROOT, "data", "local", "Videos")
WEIGHTS_DIR = os.path.join(PROJECT_ROOT, "weights")
OUT_ROOT = os.path.join(PROJECT_ROOT, "results", "dashboard")
ZONE_DIR = os.path.join(PROJECT_ROOT, "zones")
RECOMMENDED = "yolo11m_final_50ep_int8_480_openvino_model"
TARGET_FPS = 10.0
VIEW_HEIGHT = 600                      # px height of the live view (portrait fits fully)
C_PEOPLE, C_MISSING = "#338ced", "#dc3c3d"
COLUMNS = ["timestamp_s", "frame", "track_id", "violation_type", "zone", "wall_time",
           "snapshot", "camera", "false_alarm"]
LABEL = {"no_helmet": "No helmet", "no_vest": "No vest"}

st.set_page_config(page_title="PPE Compliance Monitor", page_icon=":material/engineering:",
                   layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 1rem;}
.pill {display:inline-block; padding:2px 12px; border-radius:999px; font-size:0.85rem;
       font-weight:600; margin-left:10px; vertical-align:middle;}
.pill-idle {background:#383838; color:#ececec;}
.pill-live {background:#1b64be; color:#ffffff;}
.pill-done {background:#0f6b1c; color:#ffffff;}
.pill-err  {background:#8f1f20; color:#ffffff;}
.sub {font-size:0.85rem; color:#b5b5b5;}
.alert-meta {font-size:0.85rem; color:#b5b5b5; line-height:1.35;}
.alert-type {font-weight:700; color:#ececec;}
</style>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def model_label(path):
    b = os.path.basename(path.rstrip("/\\"))
    m = re.search(r"_(fp32|int8)_(\d+)_openvino_model$", b)
    if m:
        prec, size = m.groups()
        speed = "fast" if prec == "int8" else "slow"
        tag = "  (recommended)" if b == RECOMMENDED else ""
        return f"OpenVINO {prec.upper()} · {size} px · {speed}{tag}"
    if b.endswith(".onnx"):
        return f"ONNX · {b}"
    return f"PyTorch original · {b} · slow"


def list_models():
    found = [p for p in sorted(glob.glob(os.path.join(WEIGHTS_DIR, "optimized", "*_openvino_model")))
             if os.path.isdir(p)]
    found += sorted(glob.glob(os.path.join(WEIGHTS_DIR, "optimized", "*.onnx")))
    found += [p for p in sorted(glob.glob(os.path.join(WEIGHTS_DIR, "*.pt")))
              if "final" in os.path.basename(p) and "yolo" in os.path.basename(p)]
    found.sort(key=lambda p: (os.path.basename(p) != RECOMMENDED, p))   # recommended first
    return found


def list_videos():
    exts = (".mp4", ".avi", ".mov", ".mkv")
    return sorted(p for p in glob.glob(os.path.join(VIDEO_DIR, "*")) if p.lower().endswith(exts))


def video_info(path):
    cap = cv2.VideoCapture(path)
    info = {"fps": cap.get(cv2.CAP_PROP_FPS) or 25.0,
            "w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "n": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    return info


def on_battery():
    try:
        import psutil
        b = psutil.sensors_battery()
        return b is not None and not b.power_plugged
    except Exception:
        return False


@st.cache_resource(show_spinner="Loading the detection model ...")
def cached_model(path):
    return load_model(path)


def new_session():
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    d = os.path.join(OUT_ROOT, stamp)
    os.makedirs(os.path.join(d, "snapshots"), exist_ok=True)
    st.session_state.update(session_dir=d, alerts=[], video_seconds=0.0, runs=[], status="idle")


def save_alerts():
    d = st.session_state.session_dir
    pd.DataFrame(st.session_state.alerts, columns=COLUMNS).to_csv(
        os.path.join(d, "alerts.csv"), index=False)
    with open(os.path.join(d, "session.json"), "w", encoding="utf-8") as fh:
        json.dump({"video_seconds_processed": round(st.session_state.video_seconds, 2),
                   "alerts": len(st.session_state.alerts),
                   "false_alarms": sum(bool(a.get("false_alarm")) for a in st.session_state.alerts),
                   "runs": st.session_state.runs}, fh, indent=2)


def fmt_t(s):
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}"


if "session_dir" not in st.session_state:
    new_session()

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
models, videos = list_models(), list_videos()
with st.sidebar:
    st.header(":material/videocam: Camera")
    if not videos:
        st.error(f"No videos found in {VIDEO_DIR}.")
        st.stop()
    video_path = st.selectbox("Camera / video", videos, format_func=os.path.basename,
                              index=next((i for i, v in enumerate(videos) if "NO_H_NO_V" in v), 0))
    vinfo = video_info(video_path)
    st.caption(f"{vinfo['w']}×{vinfo['h']} · {vinfo['fps']:.0f} fps · "
               f"{fmt_t(vinfo['n'] / vinfo['fps'])} min")

    zone_files = sorted(glob.glob(os.path.join(ZONE_DIR, "*.json")))
    zone_choice = st.selectbox("Danger zone", ["Whole frame"] + zone_files,
                               format_func=lambda p: p if p == "Whole frame"
                               else os.path.splitext(os.path.basename(p))[0])
    zone_name = st.text_input("Zone name", "Zone A", max_chars=30)

    st.header(":material/neurology: Detection model")
    if not models:
        st.error("No trained model found in weights/. See docs/SETUP_GUIDE.md.")
        st.stop()
    model_path = st.selectbox("Model", models, format_func=model_label)
    if os.path.basename(model_path) != RECOMMENDED:
        st.warning("This model is slower than the recommended one and may not reach 10 fps.",
                   icon=":material/speed:")

    fixed = model_imgsz(model_path)
    auto_stride = max(1, round(vinfo["fps"] / TARGET_FPS))
    with st.expander("Advanced settings"):
        if fixed:
            imgsz = fixed
            st.caption(f"Input size {fixed} px (fixed by this model).")
        else:
            imgsz = st.select_slider("Model input size", [320, 416, 480, 640], value=640)
        stride = st.select_slider("Process every N-th frame", [1, 2, 3, 4], value=auto_stride,
                                  help=f"{auto_stride} gives about "
                                       f"{vinfo['fps'] / auto_stride:.0f} processed frames per second.")
        conf = st.slider("PPE confidence", 0.10, 0.90, 0.30, 0.05)
        threshold = st.slider("Seconds in zone before an alert", 1.0, 10.0, 3.0, 0.5)
        enhance = st.toggle("Auto-denoise grainy frames", value=True)
        st.toggle("Blur faces", value=True, disabled=True, help="Always on (privacy).")

    if on_battery():
        st.warning("Laptop is on battery: plug in the charger for full speed.",
                   icon=":material/battery_alert:")

    st.divider()
    start = st.button("Start monitoring", type="primary", icon=":material/play_arrow:",
                      width="stretch")
    st.button("Stop", icon=":material/stop:", width="stretch",
              help="Stops the current video. Alerts so far are kept.")
    if st.button("New session (clear alerts)", icon=":material/restart_alt:", width="stretch"):
        new_session()
        st.rerun()

# --------------------------------------------------------------------------- #
# Header + live area
# --------------------------------------------------------------------------- #
status_ph = st.empty()


def show_status(kind, text):
    status_ph.markdown(
        f"<h2 style='margin-bottom:0'>PPE Compliance Monitor"
        f"<span class='pill pill-{kind}'>{text}</span></h2>"
        f"<div class='sub'>Runs only on this computer · faces blurred · "
        f"only alert records and blurred snapshots are stored</div>",
        unsafe_allow_html=True)


show_status("done" if st.session_state.status == "done" else "idle",
            "Finished" if st.session_state.status == "done" else "Idle")

kpi = [c.empty() for c in st.columns(6)]


def show_kpis(fps=None, people=None, ok=None, missing=None):
    alerts = st.session_state.alerts
    fa = sum(1 for a in alerts if a.get("false_alarm"))
    hours = st.session_state.video_seconds / 3600.0
    kpi[0].metric("Speed", f"{fps:.1f} fps" if fps else "–",
                  delta=(f"{fps - TARGET_FPS:+.1f} vs 10 fps target" if fps else None),
                  delta_color="normal", border=True)
    kpi[1].metric("People in view", "–" if people is None else people, border=True)
    kpi[2].metric("Compliant now", "–" if ok is None else ok, border=True,
                  help="Helmet AND vest seen.")
    kpi[3].metric("Missing PPE now", "–" if missing is None else missing, border=True,
                  help="No helmet or no vest seen (alert only after the zone time).")
    kpi[4].metric("Alerts", len(alerts), border=True)
    kpi[5].metric("False alarms / hour", f"{fa / hours:.1f}" if hours > 0 else "–", border=True,
                  help=f"{fa} marked false over {st.session_state.video_seconds / 60:.1f} min of video")


show_kpis()
progress_ph = st.empty()

# the live view's column width follows the video's shape so a portrait video fits completely
aspect = vinfo["w"] / max(1, vinfo["h"])
view_w = int(min(900, VIEW_HEIGHT * aspect))
left, right = st.columns([view_w, max(400, 1100 - view_w)], gap="medium")
with left:
    view_ph = st.empty()
with right:
    st.markdown("**People in view vs missing PPE**")
    chart_ph = st.empty()
    st.markdown("**Latest alerts**")
    feed_ph = st.empty()


def show_feed():
    alerts = st.session_state.alerts
    with feed_ph.container():
        if not alerts:
            st.info("No alerts yet.", icon=":material/verified_user:")
            return
        for a in list(reversed(alerts))[:4]:
            with st.container(border=True):
                c1, c2 = st.columns([1, 2])
                if a.get("snapshot") and os.path.isfile(a["snapshot"]):
                    c1.image(a["snapshot"], width="stretch")
                c2.markdown(
                    f"<div class='alert-type'>{LABEL.get(a['violation_type'], a['violation_type'])}"
                    f"</div><div class='alert-meta'>Worker ID {a['track_id']} · {a['zone']}<br>"
                    f"{a['camera']} · video {fmt_t(a['time_s'])}<br>"
                    f"{a['wall_time'].replace('T', ' ')}</div>",
                    unsafe_allow_html=True)


def show_chart(rows):
    if rows:
        df = pd.DataFrame(rows).set_index("video time (s)")
        chart_ph.line_chart(df, color=[C_PEOPLE, C_MISSING], height=200,
                            x_label="video time (s)", y_label="people")
    else:
        chart_ph.caption("Starts when monitoring starts.")


show_feed()
show_chart([])
if not start:
    with view_ph.container():
        st.info("Choose a camera and press **Start monitoring** in the left panel.",
                icon=":material/play_circle:")

# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
if start:
    show_status("live", "Monitoring")
    try:
        model = cached_model(model_path)
        zone = None if zone_choice == "Whole frame" else load_zone_polygon(zone_choice)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {video_path}")
        camera = os.path.splitext(os.path.basename(video_path))[0]
        pipe = PPEPipeline(model, vinfo["fps"] / stride, vinfo["w"], vinfo["h"], zone=zone,
                           zone_name=zone_name, conf=conf, imgsz=imgsz,
                           threshold_seconds=threshold, blur_faces=True,
                           snapshot_dir=os.path.join(st.session_state.session_dir, "snapshots"),
                           enhance_mode="auto" if enhance else "off", camera=camera)
        total = max(1, vinfo["n"] // stride)
        idx, times, rows = 0, [], []
        person_frames = ok_frames = miss_frames = 0
        while True:
            ok, frame = cap.read()
            for _ in range(stride - 1):
                if ok:
                    cap.grab()
            if not ok:
                break
            t0 = time.perf_counter()
            res = pipe.step(frame, idx, draw=True)
            times.append(time.perf_counter() - t0)
            st.session_state.video_seconds += stride / vinfo["fps"]
            vt = idx * stride / vinfo["fps"]

            n_ok = sum(1 for a in res["assoc"] if a["helmet"] == "helmet" and a["vest"] == "vest")
            n_miss = sum(1 for a in res["assoc"] if a["helmet"] == "no_helmet" or a["vest"] == "no_vest")
            person_frames += len(res["assoc"])
            ok_frames += n_ok
            miss_frames += n_miss
            rows.append({"video time (s)": round(vt, 1), "People in view": len(res["persons"]),
                         "Missing PPE": n_miss})

            for a in res["new_alerts"]:
                a["false_alarm"] = False
                st.session_state.alerts.append(a)
                st.toast(f"{LABEL.get(a['violation_type'])}: worker {a['track_id']} in {a['zone']}",
                         icon=":material/warning:")
                save_alerts()
                show_feed()

            out = res["frame"]
            h, w = out.shape[:2]
            disp = cv2.resize(out, (int(VIEW_HEIGHT * w / h), VIEW_HEIGHT),
                              interpolation=cv2.INTER_AREA)
            view_ph.image(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB), channels="RGB")
            recent = times[-20:]
            show_kpis(len(recent) / sum(recent), len(res["persons"]), n_ok, n_miss)
            progress_ph.progress(min(1.0, (idx + 1) / total),
                                 text=f"{camera} · {fmt_t(vt)} / {fmt_t(vinfo['n'] / vinfo['fps'])}")
            if idx % 5 == 0:
                show_chart(rows)
            idx += 1
        cap.release()
        show_chart(rows)
        avg_fps = len(times) / sum(times) if times else 0.0
        st.session_state.runs.append({
            "camera": camera, "model": os.path.basename(model_path), "frames": idx,
            "stride": stride, "avg_pipeline_fps": round(avg_fps, 2),
            "person_frames": person_frames, "compliant_person_frames": ok_frames,
            "missing_ppe_person_frames": miss_frames,
            "alerts": sum(1 for a in st.session_state.alerts if a.get("camera") == camera)})
        st.session_state.status = "done"
        save_alerts()
        show_status("done", "Finished")
        show_kpis(avg_fps)
        progress_ph.progress(1.0, text=f"{camera} · finished · {idx} frames · "
                                       f"average {avg_fps:.1f} fps")
    except Exception as exc:                          # keep the page usable on any error
        show_status("err", "Problem")
        st.error(f"Monitoring stopped: {exc}", icon=":material/error:")

# --------------------------------------------------------------------------- #
# Summary + review
# --------------------------------------------------------------------------- #
st.divider()
st.subheader(":material/fact_check: Session review")
alerts = st.session_state.alerts
runs = st.session_state.runs
if runs:
    r = runs[-1]
    known = r["compliant_person_frames"] + r["missing_ppe_person_frames"]
    s = st.columns(4)
    s[0].metric("Last video", r["camera"], border=True)
    s[1].metric("Average speed", f"{r['avg_pipeline_fps']:.1f} fps", border=True)
    s[2].metric("Compliance (when visible)",
                f"{100 * r['compliant_person_frames'] / known:.0f}%" if known else "–", border=True,
                help="Share of person-frames with helmet AND vest, among those where the "
                     "model could see compliant or missing PPE.")
    s[3].metric("Alerts from this video", r["alerts"], border=True)

if not alerts:
    st.caption("Alerts appear here after monitoring. Tick **False alarm** for any alert that "
               "was wrong; the false-alarm rate updates at the top.")
else:
    df = pd.DataFrame(alerts, columns=COLUMNS)
    view = df[["wall_time", "camera", "zone", "track_id", "violation_type", "false_alarm"]].copy()
    view["violation_type"] = view["violation_type"].map(LABEL).fillna(view["violation_type"])
    view["wall_time"] = view["wall_time"].str.replace("T", " ")
    edited = st.data_editor(
        view, hide_index=True, width="stretch", key="review",
        column_config={"wall_time": "Time", "camera": "Camera", "zone": "Zone",
                       "track_id": "Worker ID", "violation_type": "Missing",
                       "false_alarm": st.column_config.CheckboxColumn("False alarm")},
        disabled=["wall_time", "camera", "zone", "track_id", "violation_type"])
    changed = False
    for i, v in enumerate(edited["false_alarm"].tolist()):
        if bool(alerts[i].get("false_alarm")) != bool(v):
            alerts[i]["false_alarm"] = bool(v)
            changed = True
    if changed:
        save_alerts()
        st.rerun()
    c1, c2 = st.columns([1, 3])
    c1.download_button("Download alerts (CSV)", df.drop(columns=["snapshot"]).to_csv(index=False),
                       file_name="ppe_alerts.csv", mime="text/csv", icon=":material/download:")
    c2.caption(f"Saved in {st.session_state.session_dir} · keep 30 days (docs/SETUP_GUIDE.md)")
    st.markdown("**Snapshots** (faces blurred)")
    cols = st.columns(4)
    for i, a in enumerate(reversed(alerts[-8:])):
        if a.get("snapshot") and os.path.isfile(a["snapshot"]):
            cols[i % 4].image(a["snapshot"], width="stretch",
                              caption=f"{LABEL.get(a['violation_type'])} · worker {a['track_id']} · "
                                      f"{a['wall_time'][11:]}")
