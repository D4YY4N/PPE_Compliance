"""
run_pipeline.py  —  Deliverable 1: end-to-end detection -> tracking ->
association -> violation pipeline (person-only for now).

It reads a video, runs a pretrained Ultralytics YOLO restricted to the person
class, tracks people with ByteTrack, feeds the boxes to associate.py and
violation.py (with PLACEHOLDER PPE until your trained model is ready), draws
boxes, track IDs, the danger-zone polygon and alerts onto each frame, and
writes an annotated output video plus results/alerts.csv.

The model weights path is an argument, so you can swap in your trained model
later without touching this file.

Modes:
  * Real run:        python src/run_pipeline.py <video> --weights yolov8n.pt
  * No-model demo:   python src/run_pipeline.py --synthetic-demo
                     (scripted moving people, no YOLO, to see the wiring work)

Compatible with Python 3.11+.
"""

import os
import sys
import csv
import json
import argparse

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

SEED = 42
np.random.seed(SEED)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# Colors (BGR)
C_OK = (0, 180, 0)
C_UNKNOWN = (0, 170, 255)
C_VIOLATION = (0, 0, 230)
C_ZONE = (0, 220, 220)
C_ALERT = (0, 0, 255)


# --------------------------------------------------------------------------- #
# Zone
# --------------------------------------------------------------------------- #
def default_zone(width, height):
    """Danger zone = whole frame (used when no --zone file is given)."""
    return [(0, 0), (width, 0), (width, height), (0, height)]


# --------------------------------------------------------------------------- #
# PLACEHOLDER PPE  (replace with your trained PPE detector's boxes later)
# --------------------------------------------------------------------------- #
def placeholder_ppe(persons, tids, mode):
    """Return a ppe_by_class dict for one frame.

    This is a STUB standing in for a real PPE detector. When your trained
    model is ready, build this dict from its helmet/vest detections instead.

      mode='none'      -> no PPE boxes (everyone 'unknown', no violations)
      mode='compliant' -> everyone gets a helmet + vest
      mode='demo'      -> deterministic: even track IDs are missing their
                          helmet (a violation), odd IDs are compliant
    """
    ppe = {"helmet": [], "no_helmet": [], "vest": [], "no_vest": []}
    if mode == "none":
        return ppe
    for box, tid in zip(persons, tids):
        x1, y1, x2, y2 = box
        w = x2 - x1
        h = y2 - y1
        head = (x1 + 0.3 * w, y1 + 0.02 * h, x1 + 0.7 * w, y1 + 0.18 * h)
        torso = (x1 + 0.25 * w, y1 + 0.35 * h, x1 + 0.75 * w, y1 + 0.65 * h)
        if mode == "compliant":
            ppe["helmet"].append(head)
            ppe["vest"].append(torso)
        elif mode == "demo":
            if tid % 2 == 0:
                ppe["no_helmet"].append(head)   # violation
            else:
                ppe["helmet"].append(head)
            ppe["vest"].append(torso)           # everyone has a vest in demo
    return ppe


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def draw_zone(frame, polygon):
    pts = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [pts], isClosed=True, color=C_ZONE, thickness=2)
    cv2.putText(frame, "DANGER ZONE", (int(polygon[0][0]) + 5, int(polygon[0][1]) + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, C_ZONE, 2, cv2.LINE_AA)


def draw_person(frame, box, tid, helmet, vest):
    x1, y1, x2, y2 = [int(v) for v in box]
    non_compliant = (helmet == "no_helmet") or (vest == "no_vest")
    unknown = (helmet == "unknown") and (vest == "unknown")
    color = C_VIOLATION if non_compliant else (C_UNKNOWN if unknown else C_OK)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"ID {tid}  H:{helmet}  V:{vest}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, label, (x1 + 3, max(10, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    # feet marker (the point tested against the zone)
    fx, fy = bottom_center(box)
    cv2.circle(frame, (int(fx), int(fy)), 4, color, -1)


def draw_alert_banner(frame, new_alerts, total_alerts):
    if new_alerts:
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), C_ALERT, -1)
        txt = "ALERT: " + ", ".join(
            f"ID {a['track_id']} {a['violation_type']}" for a in new_alerts)
        cv2.putText(frame, txt[:120], (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"alerts: {total_alerts}", (8, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Per-frame processing (shared by real + synthetic modes)
# --------------------------------------------------------------------------- #
def process_frame(frame, persons, tids, frame_idx, fps, zone, monitor,
                  ppe_mode, csv_writer, state):
    ppe = placeholder_ppe(persons, tids, ppe_mode)
    assoc = associate_frame(persons, ppe)

    tracks = []
    for i, tid in enumerate(tids):
        a = assoc[i]
        tracks.append({
            "track_id": tid,
            "point": bottom_center(persons[i]),
            "violations": raw_violations_from_status(a["has_helmet"], a["has_vest"]),
        })
        draw_person(frame, persons[i], tid, a["helmet"], a["vest"])

    new_alerts = monitor.update(frame_idx, tracks)
    for a in new_alerts:
        csv_writer.writerow([a["time_s"], a["frame"], a["track_id"], a["violation_type"]])
        state["total_alerts"] += 1

    draw_zone(frame, zone)
    draw_alert_banner(frame, new_alerts, state["total_alerts"])
    return frame


# --------------------------------------------------------------------------- #
# Synthetic demo (no model, no input video)
# --------------------------------------------------------------------------- #
def synthetic_frames(width, height, n_frames):
    """Yield (frame, persons, tids): two people in separate lanes (no crossing)
    so the demo is clean. Track 2 (even id) registers as a no-helmet violation
    in 'demo' mode and should produce exactly one alert."""
    for f in range(n_frames):
        frame = np.full((height, width, 3), 60, dtype=np.uint8)
        ax = 60 + (f % 40)                # left lane, drifts 60..99
        bx = 440 - (f % 40)               # right lane, drifts 401..440
        pA = (ax, 150, ax + 70, 400)      # track id 1 (odd -> compliant)
        pB = (bx, 150, bx + 70, 400)      # track id 2 (even -> no_helmet)
        yield frame, [pA, pB], [1, 2]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="PPE compliance pipeline (person-only).")
    ap.add_argument("video", nargs="?", default=None, help="Input video path.")
    ap.add_argument("--weights", default="yolov8n.pt",
                    help="YOLO weights path (swap in your trained model later).")
    ap.add_argument("--zone", default=None, help="Danger-zone polygon JSON (default: whole frame).")
    ap.add_argument("--output", default=os.path.join(RESULTS_DIR, "pipeline_output.mp4"))
    ap.add_argument("--csv", default=os.path.join(RESULTS_DIR, "alerts.csv"))
    ap.add_argument("--person-class", type=int, default=0, help="Person class id in the model.")
    ap.add_argument("--conf", type=float, default=0.3, help="Detection confidence threshold.")
    ap.add_argument("--device", default=None, help="torch device, e.g. 0 or cpu.")
    ap.add_argument("--ppe-mode", choices=["none", "compliant", "demo"], default="demo",
                    help="Placeholder PPE behaviour until the trained model exists.")
    ap.add_argument("--window-size", type=int, default=5)
    ap.add_argument("--threshold-seconds", type=float, default=3.0)
    ap.add_argument("--max-frames", type=int, default=None, help="Stop after N frames (debug).")
    ap.add_argument("--synthetic-demo", action="store_true",
                    help="Run scripted people without YOLO or an input video.")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    csv_fh = open(args.csv, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_fh)
    csv_writer.writerow(["timestamp_s", "frame", "track_id", "violation_type"])
    state = {"total_alerts": 0}
    writer = None

    # ---------------- Synthetic demo path ----------------
    if args.synthetic_demo:
        width, height, fps, n = 640, 480, 10.0, 120
        zone = load_zone_polygon(args.zone) if args.zone else default_zone(width, height)
        if not args.zone:
            print("No --zone given: danger zone = whole frame.")
        monitor = ViolationMonitor(zone, fps, window_size=args.window_size,
                                   threshold_seconds=args.threshold_seconds)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
        print(f"Synthetic demo: {n} frames @ {fps} fps, ppe-mode={args.ppe_mode}")
        for frame_idx, (frame, persons, tids) in enumerate(
                synthetic_frames(width, height, n)):
            out = process_frame(frame, persons, tids, frame_idx, fps, zone,
                                monitor, args.ppe_mode, csv_writer, state)
            writer.write(out)
        writer.release()
        csv_fh.close()
        print(f"Wrote video: {args.output}")
        print(f"Wrote alerts CSV: {args.csv}  (total alerts: {state['total_alerts']})")
        return

    # ---------------- Real YOLO + ByteTrack path ----------------
    if not args.video or not os.path.isfile(args.video):
        print("Please pass an input video path (or use --synthetic-demo).")
        sys.exit(1)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    zone = load_zone_polygon(args.zone) if args.zone else default_zone(width, height)
    if not args.zone:
        print("No --zone given: danger zone = whole frame.")
    monitor = ViolationMonitor(zone, fps, window_size=args.window_size,
                               threshold_seconds=args.threshold_seconds)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    try:
        from ultralytics import YOLO
    except Exception as exc:
        print(f"Could not import ultralytics: {exc}")
        sys.exit(1)

    print(f"Loading weights: {args.weights}")
    model = YOLO(args.weights)
    print(f"Running detection+ByteTrack on {args.video} "
          f"({width}x{height} @ {fps:.2f} fps), ppe-mode={args.ppe_mode}")

    results = model.track(
        source=args.video, stream=True, persist=True,
        classes=[args.person_class], tracker="bytetrack.yaml",
        conf=args.conf, device=args.device, verbose=False,
    )

    for frame_idx, r in enumerate(results):
        if args.max_frames is not None and frame_idx >= args.max_frames:
            break
        frame = r.orig_img.copy()
        persons, tids = [], []
        boxes = r.boxes
        if boxes is not None and boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            ids = boxes.id.int().cpu().numpy()
            for b, tid in zip(xyxy, ids):
                persons.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
                tids.append(int(tid))
        out = process_frame(frame, persons, tids, frame_idx, fps, zone,
                            monitor, args.ppe_mode, csv_writer, state)
        writer.write(out)
        if frame_idx % 50 == 0:
            print(f"  frame {frame_idx} ... {len(persons)} person(s), "
                  f"{state['total_alerts']} alerts so far")

    writer.release()
    csv_fh.close()
    print(f"Done. Wrote video: {args.output}")
    print(f"Wrote alerts CSV: {args.csv}  (total alerts: {state['total_alerts']})")


if __name__ == "__main__":
    main()
