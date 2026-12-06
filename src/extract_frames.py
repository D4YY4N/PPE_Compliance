"""
extract_frames.py  —  Deliverable 1, Task 1: sample frames from local videos.

Usage:
    python src/extract_frames.py <videos_folder> <output_folder> --every-seconds 2
    python src/extract_frames.py <videos_folder> <output_folder> --every-seconds 2 \
        --sh17-images <path-to-SH17/images>

What it does:
    1. For each video in <videos_folder>, grabs one frame every N seconds.
    2. Drops near-duplicate frames using a perceptual hash (dHash), so you do
       not label the same scene twice.
    3. Saves kept frames as <videoname>_<frameindex>.jpg inside a per-video
       subfolder of <output_folder>, so you can assign a whole video to
       train or test by moving its folder.
    4. If an SH17 image folder is given, flags any extracted frame that is
       visually close to an SH17 image (possible leakage) and writes the list
       to results/sh17_duplicates.csv.

Perceptual hashing is self-contained (OpenCV + NumPy); no extra libraries.
"""

import os
import sys
import csv
import glob
import time
import argparse

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import cv2

cv2.setNumThreads(2)          # keep the laptop cool: no parallel decoding

SEED = 42
np.random.seed(SEED)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv", ".flv", ".webm")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


# --------------------------------------------------------------------------- #
# Perceptual hash (difference hash, 64-bit)
# --------------------------------------------------------------------------- #
def dhash(image_bgr, hash_size=8):
    """Return a 64-bit difference hash as a Python int."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size),
                         interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]          # 8x8 booleans
    packed = np.packbits(diff.flatten())             # 8 bytes
    return int.from_bytes(packed.tobytes(), "big")   # 0 .. 2**64-1


def hamming(a, b):
    """Bit difference between two 64-bit int hashes."""
    return bin(a ^ b).count("1")


# --------------------------------------------------------------------------- #
# SH17 reference hashes (for leakage check)
# --------------------------------------------------------------------------- #
def load_sh17_hashes(sh17_dir):
    """Hash every SH17 image. Returns (uint64 array, list of file paths)."""
    paths = []
    for ext in IMAGE_EXTS:
        paths.extend(glob.glob(os.path.join(sh17_dir, "**", "*" + ext),
                               recursive=True))
    paths = sorted(paths)
    hashes = []
    kept_paths = []
    print(f"  Hashing {len(paths)} SH17 images for the leakage check ...")
    for i, p in enumerate(paths, 1):
        img = cv2.imread(p)
        if img is None:
            continue
        hashes.append(dhash(img))
        kept_paths.append(p)
        if i % 1000 == 0:
            print(f"    ... {i}/{len(paths)}")
    return np.array(hashes, dtype=np.uint64), kept_paths


def closest_sh17(frame_hash, sh17_hashes):
    """Return (min_distance, index) of the nearest SH17 hash."""
    x = sh17_hashes ^ np.uint64(frame_hash)
    dist = np.bitwise_count(x)          # per-element popcount (numpy >= 2.0)
    idx = int(np.argmin(dist))
    return int(dist[idx]), idx


# --------------------------------------------------------------------------- #
# Frame extraction
# --------------------------------------------------------------------------- #
def extract_from_video(video_path, out_dir, every_seconds, dup_threshold):
    """Sample + dedup frames from one video. Returns list of saved dicts."""
    name = os.path.splitext(os.path.basename(video_path))[0]
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [skip] could not open {video_path}")
        return []

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 0:    # 0 / NaN guard
        fps = 25.0
        print(f"  [warn] {name}: unknown fps, assuming 25")
    interval = max(1, int(round(fps * every_seconds)))

    vid_out = os.path.join(out_dir, name)
    os.makedirs(vid_out, exist_ok=True)

    kept_hashes = []
    saved = []
    frame_idx = -1
    grabbed = 0
    dropped = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % interval != 0:
            continue
        grabbed += 1
        h = dhash(frame)
        # near-duplicate against anything already kept from this video
        if any(hamming(h, kh) <= dup_threshold for kh in kept_hashes):
            dropped += 1
            continue
        kept_hashes.append(h)
        fname = f"{name}_{frame_idx}.jpg"
        fpath = os.path.join(vid_out, fname)
        cv2.imwrite(fpath, frame)
        saved.append({"video": name, "frame_index": frame_idx,
                      "path": fpath, "hash": h})
    cap.release()
    print(f"  {name}: fps={fps:.2f}, every {interval} frames -> "
          f"{grabbed} sampled, {dropped} near-dupes dropped, "
          f"{len(saved)} kept -> {vid_out}")
    return saved


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Sample + dedup frames from videos.")
    ap.add_argument("videos_folder", help="Folder containing input videos.")
    ap.add_argument("output_folder", help="Where to write per-video frame folders.")
    ap.add_argument("--every-seconds", type=float, default=2.0,
                    help="Seconds between sampled frames (default 2).")
    ap.add_argument("--dup-threshold", type=int, default=5,
                    help="Max hash distance to treat two frames as duplicates (default 5).")
    ap.add_argument("--sh17-images", default=None,
                    help="Optional SH17 image folder to check for leakage.")
    ap.add_argument("--sh17-threshold", type=int, default=5,
                    help="Max hash distance to flag a frame as matching SH17 (default 5).")
    args = ap.parse_args()

    os.makedirs(args.output_folder, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    videos = []
    for ext in VIDEO_EXTS:
        videos.extend(glob.glob(os.path.join(args.videos_folder, "**", "*" + ext),
                                recursive=True))
    videos = sorted(videos)
    if not videos:
        print(f"No videos found in: {args.videos_folder}")
        sys.exit(1)

    print("=" * 70)
    print(f"EXTRACTING FRAMES  (every {args.every_seconds}s, "
          f"dup-threshold {args.dup_threshold})")
    print("=" * 70)
    print(f"  Found {len(videos)} video(s).")

    all_saved = []
    for i, v in enumerate(videos):
        if i > 0:
            time.sleep(1.0)       # short cool-down between videos
        all_saved.extend(
            extract_from_video(v, args.output_folder,
                               args.every_seconds, args.dup_threshold))

    total = len(all_saved)
    print(f"\n  TOTAL kept frames: {total}")

    # ---- optional SH17 leakage check ----
    if args.sh17_images:
        print("\n" + "=" * 70)
        print("SH17 LEAKAGE CHECK (perceptual-hash match)")
        print("=" * 70)
        sh17_hashes, sh17_paths = load_sh17_hashes(args.sh17_images)
        flagged = []
        if len(sh17_hashes) == 0:
            print("  No SH17 images could be read; skipping.")
        else:
            for item in all_saved:
                dist, idx = closest_sh17(item["hash"], sh17_hashes)
                if dist <= args.sh17_threshold:
                    flagged.append({
                        "extracted_frame": item["path"],
                        "video": item["video"],
                        "frame_index": item["frame_index"],
                        "nearest_sh17_image": sh17_paths[idx],
                        "hamming_distance": dist,
                    })
        out_csv = os.path.join(RESULTS_DIR, "sh17_duplicates.csv")
        with open(out_csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=[
                "extracted_frame", "video", "frame_index",
                "nearest_sh17_image", "hamming_distance"])
            writer.writeheader()
            writer.writerows(flagged)
        print(f"  Flagged {len(flagged)} of {total} frames as close to SH17.")
        print(f"  Written: {out_csv}")

    print("\nDone.")


if __name__ == "__main__":
    main()
