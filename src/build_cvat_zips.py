"""
build_cvat_zips.py  —  Deliverable 1, Stage 3: split frames into CVAT zips.

Usage:
    python src/build_cvat_zips.py
    python src/build_cvat_zips.py --split data/local/split.json \
        --frames data/local/frames --labels data/local/labels

What it does:
    1. Reads a split file (data/local/split.json) listing which whole videos
       go to "test" and which to "train" (folder names = video file names
       without .mp4).
    2. Checks that no video appears in both splits, and that every listed
       video actually has a frames folder, then stops if either fails.
    3. Builds one CVAT "YOLO 1.1" zip per split (obj.names, obj.data,
       train.txt, obj_train_data/) from the EXISTING frames and prelabel
       labels — it only reads them, never deletes or moves anything.
    4. Prints the no-overlap check plus the frame count and video names in
       each split.

Classes are fixed in this order: person, helmet, no_helmet, vest, no_vest.
"""

import os
import sys
import json
import zipfile
import argparse

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

CLASS_ORDER = ["person", "helmet", "no_helmet", "vest", "no_vest"]
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def list_frames(video_dir):
    """Sorted image paths directly inside one video's frames folder."""
    out = []
    for f in sorted(os.listdir(video_dir)):
        if f.lower().endswith(IMAGE_EXTS):
            out.append(os.path.join(video_dir, f))
    return out


def build_zip(zip_path, videos, frames_root, labels_root):
    """Write one CVAT YOLO 1.1 zip for the given list of videos.

    Returns the number of frames packed."""
    train_list = []
    n_frames = 0
    os.makedirs(os.path.dirname(zip_path) or ".", exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for video in videos:
            vdir = os.path.join(frames_root, video)
            for img_path in list_frames(vdir):
                base = os.path.basename(img_path)             # already unique
                stem = os.path.splitext(base)[0]
                label_path = os.path.join(labels_root, video, stem + ".txt")
                zf.write(img_path, f"obj_train_data/{base}")
                if os.path.isfile(label_path):
                    zf.write(label_path, f"obj_train_data/{stem}.txt")
                else:
                    zf.writestr(f"obj_train_data/{stem}.txt", "")  # empty = no boxes
                train_list.append(f"obj_train_data/{base}")
                n_frames += 1
        zf.writestr("obj.names", "\n".join(CLASS_ORDER) + "\n")
        zf.writestr("obj.data",
                    f"classes = {len(CLASS_ORDER)}\n"
                    "train = data/train.txt\n"
                    "names = data/obj.names\n"
                    "backup = backup/\n")
        zf.writestr("train.txt", "\n".join(train_list) + "\n")
    return n_frames


def main():
    ap = argparse.ArgumentParser(description="Build per-split CVAT YOLO 1.1 zips.")
    ap.add_argument("--split", default="data/local/split.json",
                    help="JSON with 'train' and 'test' lists of video folder names.")
    ap.add_argument("--frames", default="data/local/frames",
                    help="Root of per-video frame folders (default data/local/frames).")
    ap.add_argument("--labels", default="data/local/labels",
                    help="Root of per-video label folders (default data/local/labels).")
    ap.add_argument("--test-zip", default="data/local/cvat_test.zip")
    ap.add_argument("--train-zip", default="data/local/cvat_train.zip")
    args = ap.parse_args()

    with open(args.split, encoding="utf-8") as fh:
        split = json.load(fh)
    test = list(split.get("test", []))
    train = list(split.get("train", []))

    # ---- leakage check: no video in both splits ----
    overlap = sorted(set(test) & set(train))
    print("=" * 60)
    print("SPLIT CHECK")
    print("=" * 60)
    if overlap:
        print(f"  FAIL: video(s) in BOTH splits: {overlap}")
        sys.exit(1)
    print(f"  OK: no video is in both splits (overlap = {{}}).")

    # ---- every listed video must have a frames folder ----
    missing = [v for v in test + train
               if not os.path.isdir(os.path.join(args.frames, v))]
    if missing:
        print(f"  FAIL: no frames folder for: {missing}")
        sys.exit(1)

    # ---- build the two zips ----
    n_test = build_zip(args.test_zip, test, args.frames, args.labels)
    n_train = build_zip(args.train_zip, train, args.frames, args.labels)

    # ---- report ----
    print("\nTEST  ({} videos, {} frames): {}".format(len(test), n_test, args.test_zip))
    for v in test:
        print(f"    {v}: {len(list_frames(os.path.join(args.frames, v)))} frames")
    print("\nTRAIN ({} videos, {} frames): {}".format(len(train), n_train, args.train_zip))
    for v in train:
        print(f"    {v}: {len(list_frames(os.path.join(args.frames, v)))} frames")
    print(f"\nTotal: {len(test) + len(train)} videos, {n_test + n_train} frames.")


if __name__ == "__main__":
    main()
