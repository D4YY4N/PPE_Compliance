"""
run_pipeline.py  —  end-to-end PPE compliance pipeline on a video file.

    read frame -> detect (trained model) -> track persons (ByteTrack) ->
    associate helmet/vest boxes to persons -> violation logic (zone, 5-frame
    smoothing, > 3 s rule, one alert per track+type) -> face blur -> draw ->
    alert CSV + blurred alert snapshots

The per-frame work lives in ppe_core.py (shared with the Streamlit dashboard).
The weights path is an argument: .pt, .onnx or an OpenVINO folder all work.
At the end it prints and saves the time each stage takes per frame, the
end-to-end FPS and the peak memory (results/pipeline_timing.json).

Modes:
  * Real run:       python src/run_pipeline.py <video> --weights weights/yolo11m_final_50ep.pt
  * Fast CPU run:   python src/run_pipeline.py <video> --weights weights/optimized/<openvino folder>
  * No-model demo:  python src/run_pipeline.py --synthetic-demo
                    (scripted moving people, no model, to see the wiring work)

Compatible with Python 3.11+.
"""

import os
import sys
import csv
import json
import time
import argparse
import platform

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from associate import associate_frame                       # noqa: E402
from violation import (                                     # noqa: E402
    ViolationMonitor, load_zone_polygon, bottom_center,
    raw_violations_from_status,
)
from ppe_core import (                                      # noqa: E402,F401
    PPEPipeline, STAGES, blur_face_bands, default_zone, model_imgsz, placeholder_ppe, draw_zone, draw_person,
    draw_alert_banner, C_OK, C_UNKNOWN, C_VIOLATION, C_ZONE, C_ALERT,
)

SEED = 42
np.random.seed(SEED)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
DEPLOYED_MODEL = os.path.join(PROJECT_ROOT, "weights", "optimized",
                              "yolo11m_final_50ep_int8_480_openvino_model")
CSV_HEADER = ["timestamp_s", "frame", "track_id", "violation_type", "zone", "wall_time",
              "snapshot", "camera"]


def alert_row(a):
    return [a["time_s"], a["frame"], a["track_id"], a["violation_type"],
            a.get("zone", ""), a.get("wall_time", ""), a.get("snapshot", ""), a.get("camera", "")]


# --------------------------------------------------------------------------- #
# Synthetic demo (no model, no input video)
# --------------------------------------------------------------------------- #
def process_frame(frame, persons, tids, frame_idx, fps, zone, monitor,
                  ppe_mode, csv_writer, state):
    """Placeholder-PPE frame step used by --synthetic-demo."""
    ppe = placeholder_ppe(persons, tids, ppe_mode)
    assoc = associate_frame(persons, ppe)
    tracks = []
    for i, tid in enumerate(tids):
        a = assoc[i]
        tracks.append({"track_id": tid, "point": bottom_center(persons[i]),
                       "violations": raw_violations_from_status(a["has_helmet"], a["has_vest"])})
        draw_person(frame, persons[i], tid, a["helmet"], a["vest"])
    new_alerts = monitor.update(frame_idx, tracks)
    for a in new_alerts:
        csv_writer.writerow(alert_row(a))
        state["total_alerts"] += 1
    draw_zone(frame, zone)
    draw_alert_banner(frame, new_alerts, state["total_alerts"])
    return frame


def synthetic_frames(width, height, n_frames):
    """Yield (frame, persons, tids): two people in separate lanes. Track 2 (even
    id) is a no-helmet violation in 'demo' mode and should give exactly one alert."""
    for f in range(n_frames):
        frame = np.full((height, width, 3), 60, dtype=np.uint8)
        ax = 60 + (f % 40)
        bx = 440 - (f % 40)
        yield frame, [(ax, 150, ax + 70, 400), (bx, 150, bx + 70, 400)], [1, 2]


def run_synthetic(args, csv_writer, state):
    width, height, fps, n = 640, 480, 10.0, 120
    zone = load_zone_polygon(args.zone) if args.zone else default_zone(width, height)
    if not args.zone:
        print("No --zone given: danger zone = whole frame.")
    monitor = ViolationMonitor(zone, fps, window_size=args.window_size,
                               threshold_seconds=args.threshold_seconds,
                               rearm_seconds=args.rearm_seconds)
    out_path = args.output or os.path.join(RESULTS_DIR, "pipeline_output.mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    mode = "demo" if args.ppe_mode in ("auto", "model") else args.ppe_mode
    print(f"Synthetic demo: {n} frames @ {fps} fps, ppe-mode={mode}")
    for frame_idx, (frame, persons, tids) in enumerate(synthetic_frames(width, height, n)):
        writer.write(process_frame(frame, persons, tids, frame_idx, fps, zone,
                                   monitor, mode, csv_writer, state))
    writer.release()
    print(f"Wrote video: {out_path}")


# --------------------------------------------------------------------------- #
# Real model path
# --------------------------------------------------------------------------- #
class FrameReader:
    """Reads (and decodes) the next frame in a background thread while the
    current one is being processed. OpenCV releases the GIL while decoding."""

    def __init__(self, cap, stride=1, queue_size=4, threaded=True):
        import queue
        import threading
        self.cap, self.stride = cap, stride
        self.threaded = threaded
        if threaded:
            self.q = queue.Queue(maxsize=queue_size)
            self.th = threading.Thread(target=self._run, daemon=True)
            self.stop = False
            self.th.start()

    def _read(self):
        ok, frame = self.cap.read()
        for _ in range(self.stride - 1):       # skipped frames are only grabbed, not decoded
            if ok:
                self.cap.grab()
        return frame if ok else None

    def _run(self):
        while not self.stop:
            f = self._read()
            self.q.put(f)
            if f is None:
                break

    def read(self):
        return self.q.get() if self.threaded else self._read()

    def close(self):
        if self.threaded:
            self.stop = True
            while self.th.is_alive():
                try:
                    self.q.get_nowait()
                except Exception:
                    pass
                self.th.join(timeout=0.05)


def run_real(args, csv_writer, state):
    import psutil
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Could not open video: {args.video}")
        sys.exit(1)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, args.stride)
    fps = src_fps / stride                   # rate at which frames reach the pipeline
                                             # (the alert timer counts in these frames)

    zone = load_zone_polygon(args.zone) if args.zone else None
    if not args.zone:
        print("No --zone given: danger zone = whole frame.")
    try:
        pipe = PPEPipeline(args.weights, fps, width, height, zone=zone, zone_name=args.zone_name,
                           conf=args.conf, track_conf=args.track_conf, imgsz=args.imgsz,
                           device=args.device, half=args.half, window_size=args.window_size,
                           threshold_seconds=args.threshold_seconds, tracker=args.tracker,
                           ppe_mode=args.ppe_mode, person_class=args.person_class,
                           blur_faces=not args.no_blur,
                           snapshot_dir=args.snapshot_dir or None, enhance_mode=args.enhance,
                           face_scan=args.face_scan, rearm_seconds=args.rearm_seconds,
                           camera=args.camera or os.path.splitext(os.path.basename(args.video))[0])
    except Exception as exc:
        print(f"Could not start the pipeline with {args.weights}: {exc}")
        sys.exit(1)

    writer = None
    if args.output:
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    print(f"Weights: {args.weights}  (classes: {pipe.names})")
    print(f"Video: {args.video} ({width}x{height} @ {src_fps:.2f} fps, every {stride}. frame -> "
          f"{fps:.2f} fps), ppe-mode={pipe.ppe_mode}, imgsz={args.imgsz}, "
          f"person conf>={args.track_conf}, PPE conf>={args.conf}, face blur={not args.no_blur}")

    # Timing: each stage's time is summed after the warm-up frames, then divided by the
    # number of frames -> ms per frame per stage; end-to-end fps uses the wall clock.
    proc = psutil.Process()
    sums = {k: 0.0 for k in ("decode",) + STAGES + ("write",)}
    warmup = args.warmup
    n_read = frame_idx = 0
    t_start = None
    peak_rss = proc.memory_info().rss
    reader = FrameReader(cap, stride, threaded=not args.no_thread)
    while True:
        if args.max_frames is not None and frame_idx >= args.max_frames:
            break
        t0 = time.perf_counter()
        frame = reader.read()                 # decoded in the background thread
        if frame is None:
            break
        n_read += stride
        t1 = time.perf_counter()
        # Always blur + draw: a deployment shows every frame on the dashboard,
        # so its cost belongs in the timing even when no video file is written.
        res = pipe.step(frame, frame_idx, draw=not args.no_draw)
        t2 = time.perf_counter()
        if writer is not None:
            if not args.no_blur:           # a saved video is stored data: blur face bands too
                blur_face_bands(res["frame"], res["persons"])
            writer.write(res["frame"])
        t3 = time.perf_counter()
        for a in res["new_alerts"]:           # one CSV row per alert (with snapshot path)
            csv_writer.writerow(alert_row(a))
        if frame_idx == warmup:
            t_start = t0
            proc.cpu_percent(None)            # start CPU-use counters after the warm-up
            psutil.cpu_percent(None)
        if frame_idx >= warmup:
            sums["decode"] += t1 - t0
            for k, v in res["times"].items():
                sums[k] += v
            sums["write"] += t3 - t2
        peak_rss = max(peak_rss, proc.memory_info().rss)
        if frame_idx % 50 == 0:
            print(f"  frame {frame_idx} ... {len(res['persons'])} person(s), "
                  f"{pipe.total_alerts} alerts so far")
        frame_idx += 1
    t_end = time.perf_counter()
    cpu_proc = proc.cpu_percent(None)         # % of ONE logical core, since the warm-up
    cpu_sys = psutil.cpu_percent(None)        # whole machine, % of all cores
    reader.close()
    cap.release()
    if writer is not None:
        writer.release()
    state["total_alerts"] = pipe.total_alerts

    timed = max(0, frame_idx - warmup)
    report = {
        "video": os.path.abspath(args.video), "resolution": [width, height],
        "video_fps": src_fps, "stride": stride, "pipeline_input_fps": fps,
        "weights": os.path.abspath(args.weights), "imgsz": args.imgsz, "half": args.half,
        "device": args.device or "auto", "ppe_mode": pipe.ppe_mode,
        "conf_ppe": args.conf, "conf_person": args.track_conf,
        "tracker": dict(pipe.tracker_cfg), "face_blur": not args.no_blur, "enhance": args.enhance,
        "face_scan": args.face_scan, "draw": not args.no_draw, "threaded_decode": not args.no_thread,
        "write_video": writer is not None,
        "frames_processed": frame_idx, "warmup_frames_excluded": min(warmup, frame_idx),
        "timed_frames": timed, "total_alerts": pipe.total_alerts,
        "peak_memory_mb": round(peak_rss / 2 ** 20, 1),
        "cpu_use_percent_of_all_cores": round(cpu_proc / (os.cpu_count() or 1), 1),
        "cpu_use_whole_machine_percent": round(cpu_sys, 1),
        "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
        "python": platform.python_version(), "seed": SEED,
    }
    try:
        import torch
        report["torch_threads"] = torch.get_num_threads()
    except Exception:
        pass
    if timed and t_start:
        report["ms_per_frame"] = {k: round(1000 * v / timed, 2) for k, v in sums.items()}
        report["end_to_end_fps"] = round(timed / (t_end - t_start), 2)
    print("Timing (ms per frame, after warm-up):", report.get("ms_per_frame"))
    print(f"End-to-end: {report.get('end_to_end_fps')} fps   peak memory: {report['peak_memory_mb']} MB   "
          f"CPU use: {report['cpu_use_percent_of_all_cores']}% of all cores")
    if args.timing_json:
        with open(args.timing_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"Wrote timing: {args.timing_json}")
    if writer is not None:
        print(f"Done. Wrote video: {args.output}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="PPE compliance pipeline.")
    ap.add_argument("video", nargs="?", default=None, help="Input video path.")
    ap.add_argument("--weights", default=DEPLOYED_MODEL,
                    help="Model: OpenVINO folder, .onnx or .pt (YOLO or RT-DETR). "
                         "Default: the deployed 8-bit model.")
    ap.add_argument("--zone", default=None, help="Danger-zone polygon JSON (default: whole frame).")
    ap.add_argument("--zone-name", default="Zone A", help="Zone name written on alerts.")
    ap.add_argument("--output", default=os.path.join(RESULTS_DIR, "pipeline_output.mp4"),
                    help="Annotated output video ('' = do not write a video).")
    ap.add_argument("--csv", default=os.path.join(RESULTS_DIR, "alerts.csv"))
    ap.add_argument("--snapshot-dir", default=os.path.join(RESULTS_DIR, "alert_snapshots"),
                    help="Blurred JPEG per alert ('' = no snapshots).")
    ap.add_argument("--no-blur", action="store_true", help="Do not blur faces (not for deployment).")
    ap.add_argument("--face-scan", choices=["persons", "full", "both"], default="persons",
                    help="Look for faces inside each person box (fast), the whole frame, or both.")
    ap.add_argument("--no-draw", action="store_true",
                    help="Skip face blur + drawing on frames (only for timing the model alone).")
    ap.add_argument("--no-thread", action="store_true",
                    help="Decode frames in the main thread (default: a reader thread overlaps decoding).")
    ap.add_argument("--person-class", type=int, default=None,
                    help="Person class id (default: the class named 'person', else 0).")
    ap.add_argument("--conf", type=float, default=0.3,
                    help="Minimum confidence for PPE boxes (helmet/no_helmet/vest/no_vest).")
    ap.add_argument("--track-conf", type=float, default=0.1,
                    help="Minimum person confidence passed to ByteTrack (its 2nd stage uses 0.1-0.25).")
    ap.add_argument("--tracker", default="bytetrack.yaml", help="Ultralytics tracker config.")
    ap.add_argument("--imgsz", type=int, default=None,
                    help="Model input size (default: the size an exported model was built for, else 640).")
    ap.add_argument("--stride", type=int, default=1,
                    help="Process every N-th frame (e.g. 3 turns a 30 fps camera into 10 fps).")
    ap.add_argument("--enhance", choices=["off", "auto", "low_light", "sharpen", "denoise"],
                    default="off", help="Clean-up before detection; 'auto' brightens dark frames only.")
    ap.add_argument("--half", action="store_true", help="FP16 inference (GPU only).")
    ap.add_argument("--warmup", type=int, default=10,
                    help="First N frames are not counted in the timing.")
    ap.add_argument("--timing-json", default=os.path.join(RESULTS_DIR, "pipeline_timing.json"),
                    help="Where to save per-stage timing and peak memory ('' = do not save).")
    ap.add_argument("--device", default=None, help="torch device, e.g. 0 or cpu.")
    ap.add_argument("--ppe-mode", choices=["auto", "model", "none", "compliant", "demo"],
                    default="auto",
                    help="auto/model: PPE from the trained model; none/compliant/demo: placeholder "
                         "PPE (auto falls back to demo for weights without PPE classes).")
    ap.add_argument("--window-size", type=int, default=5)
    ap.add_argument("--threshold-seconds", type=float, default=3.0)
    ap.add_argument("--rearm-seconds", type=float, default=2.0,
                    help="A person must be compliant this long before the same alert can fire again.")
    ap.add_argument("--camera", default=None, help="Camera name on alerts (default: video file name).")
    ap.add_argument("--max-frames", type=int, default=None, help="Stop after N frames (debug).")
    ap.add_argument("--synthetic-demo", action="store_true",
                    help="Run scripted people without a model or an input video.")
    args = ap.parse_args()
    if args.imgsz is None:
        args.imgsz = model_imgsz(args.weights, default=640)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    state = {"total_alerts": 0}
    with open(args.csv, "w", newline="", encoding="utf-8") as csv_fh:
        csv_writer = csv.writer(csv_fh)
        csv_writer.writerow(CSV_HEADER)
        if args.synthetic_demo:
            run_synthetic(args, csv_writer, state)
        else:
            if not args.video or not os.path.isfile(args.video):
                print("Please pass an input video path (or use --synthetic-demo).")
                sys.exit(1)
            run_real(args, csv_writer, state)
    print(f"Wrote alerts CSV: {args.csv}  (total alerts: {state['total_alerts']})")


if __name__ == "__main__":
    main()
