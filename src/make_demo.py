"""
make_demo.py  —  join annotated pipeline outputs into one short demo video.

Takes the annotated videos written by run_pipeline.py (faces already blurred),
puts each on a 720x1280 portrait canvas with a caption (clip name, alerts, measured
end-to-end FPS from its timing JSON), adds a title card, and stops at --max-seconds.

Example:
    python src/make_demo.py --run-dir results/final_run --out results/demo_2min.mp4 ^
        --clips NO_H_NO_V All_H H_and_V_Mix selfie_1V_0NH 1H_at_distance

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

W, H, FPS = 720, 1280, 25.0


def fit(frame):
    """Scale a frame to fit the 720x1280 canvas without stretching (black borders)."""
    h, w = frame.shape[:2]
    s = min(W / w, H / h)
    img = cv2.resize(frame, (int(w * s), int(h * s)))
    canvas = np.zeros((H, W, 3), np.uint8)
    y, x = (H - img.shape[0]) // 2, (W - img.shape[1]) // 2
    canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
    return canvas


def caption(img, lines):
    """Black strip with white text near the bottom of the frame."""
    y0 = H - 22 * len(lines) - 54
    cv2.rectangle(img, (0, y0 - 6), (W, H - 34), (0, 0, 0), -1)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (12, y0 + 18 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return img


def card(lines, seconds, writer):
    """Write a still title card for `seconds`; returns the number of frames written."""
    img = np.zeros((H, W, 3), np.uint8)
    for i, (t, scale) in enumerate(lines):
        (tw, _), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(img, t, ((W - tw) // 2, 420 + 60 * i), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), 2, cv2.LINE_AA)
    for _ in range(int(seconds * FPS)):
        writer.write(img)
    return int(seconds * FPS)


def open_writer(path):
    """H.264 if this OpenCV build can write it (plays everywhere), else MPEG-4."""
    for code in ("avc1", "mp4v"):
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*code), FPS, (W, H))
        if w.isOpened():
            return w, code
    raise RuntimeError("could not open a video writer")


def main():
    ap = argparse.ArgumentParser(description="Join annotated clips into a demo video.")
    ap.add_argument("--run-dir", required=True, help="Folder with <clip>.mp4, timing_<clip>.json, alerts_<clip>.csv")
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-seconds", type=float, default=120.0)
    ap.add_argument("--title", default="PPE Compliance Monitor")
    ap.add_argument("--subtitle", default="YOLO11m INT8 (OpenVINO, 480 px) on a laptop CPU")
    args = ap.parse_args()

    writer, code = open_writer(args.out)
    limit = int(args.max_seconds * FPS)
    n = card([(args.title, 1.1), (args.subtitle, 0.6),
              ("green = compliant   orange = unknown   red = missing PPE", 0.55),
              ("faces blurred on the device", 0.55)], 4, writer)
    for clip in args.clips:
        src = os.path.join(args.run_dir, clip + ".mp4")
        tj = os.path.join(args.run_dir, f"timing_{clip}.json")
        ac = os.path.join(args.run_dir, f"alerts_{clip}.csv")
        fps = json.load(open(tj, encoding="utf-8")).get("end_to_end_fps") if os.path.isfile(tj) else None
        alerts = list(csv.DictReader(open(ac, encoding="utf-8"))) if os.path.isfile(ac) else []
        cap = cv2.VideoCapture(src)
        res = f"{int(cap.get(3))}x{int(cap.get(4))}"
        lines = [f"clip: {clip}  ({res})",
                 f"alerts in clip: {len(alerts)}   measured speed: {fps} fps end to end (CPU)"]
        src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
        acc = 0.0                       # keep real-time speed: drop frames from >25 fps clips
        while n < limit:
            ok, f = cap.read()
            if not ok:
                break
            acc += FPS / src_fps
            if acc < 1.0:
                continue
            acc -= 1.0
            writer.write(caption(fit(f), lines))
            n += 1
        cap.release()
        if n >= limit:
            break
    writer.release()
    print(f"Wrote {args.out}: {n / FPS:.1f} s, codec {code}")


if __name__ == "__main__":
    main()
