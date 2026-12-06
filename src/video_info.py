"""
video_info.py  —  Deliverable 1, Stage 2: list every local video.

Usage:
    python src/video_info.py
    python src/video_info.py --videos data/local/videos --out data/local/video_info.csv

What it does:
    1. Scans the videos folder for video files (mp4/mov/avi/mkv/...).
    2. For each one, reads filename, duration (seconds), resolution (WxH),
       frames per second, and orientation (portrait / landscape / square).
    3. Prints an aligned table to the screen and writes the same rows to
       data/local/video_info.csv.
    4. Caps OpenCV to 2 threads and only reads headers (no decoding of every
       frame), so it stays light and the laptop stays cool.
"""

import os
import csv
import glob
import argparse

import cv2

cv2.setNumThreads(2)  # keep the laptop cool: no parallel decoding

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv", ".flv", ".webm")


def probe(video_path):
    """Read header info for one video. Returns a dict (or None if unreadable)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        return None
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()

    if not fps or fps != fps or fps <= 0:          # 0 / NaN guard
        fps = 0.0
    duration = (frames / fps) if (fps > 0 and frames > 0) else 0.0

    if height > width:
        orientation = "portrait"
    elif width > height:
        orientation = "landscape"
    else:
        orientation = "square"

    return {
        "filename": os.path.basename(video_path),
        "duration_s": round(duration, 1),
        "resolution": f"{width}x{height}",
        "fps": round(fps, 2),
        "orientation": orientation,
    }


def main():
    ap = argparse.ArgumentParser(description="List local videos and their properties.")
    ap.add_argument("--videos", default="data/local/videos",
                    help="Folder containing the videos (default data/local/videos).")
    ap.add_argument("--out", default="data/local/video_info.csv",
                    help="CSV output path (default data/local/video_info.csv).")
    args = ap.parse_args()

    paths = []
    for ext in VIDEO_EXTS:
        paths.extend(glob.glob(os.path.join(args.videos, "**", "*" + ext),
                               recursive=True))
    paths = sorted(set(paths))
    if not paths:
        print(f"No videos found in: {args.videos}")
        return

    rows = []
    for p in paths:
        info = probe(p)
        if info is None:
            print(f"  [skip] could not open {p}")
            continue
        rows.append(info)

    # ---- print an aligned table ----
    cols = ["filename", "duration_s", "resolution", "fps", "orientation"]
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    header = "  ".join(c.ljust(widths[c]) for c in cols)
    print(header)
    print("-" * len(header))
    for r in rows:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))
    print(f"\n{len(rows)} video(s).")

    # ---- write the CSV ----
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Written: {args.out}")


if __name__ == "__main__":
    main()
