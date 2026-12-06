"""
prelabel.py  —  Deliverable 1, Stage 2: pre-annotate frames for CVAT.

Usage:
    python src/prelabel.py
    python src/prelabel.py --frames data/local/frames \
        --weights weights/yolo11m_best.pt --conf 0.25

What it does:
    1. Runs the trained yolo11m detector on every extracted frame at the given
       confidence (default 0.25), one frame at a time on the CPU.
    2. Writes a YOLO-format label file per frame into data/local/labels/,
       mirroring the per-video frame subfolders, using the fixed 5-class order
       person, helmet, no_helmet, vest, no_vest.
    3. Packs the frames and labels into data/local/prelabels_cvat.zip in CVAT's
       "YOLO 1.1" layout (obj.names, obj.data, train.txt, obj_train_data/), so
       you can upload it to CVAT and correct the boxes by hand.
    4. Caps torch and OpenCV to 2 threads and pauses briefly between videos, so
       the laptop stays cool (CPU-only inference).

These boxes are a DRAFT only — the SH17-trained model is imperfect on your
footage, so every frame still needs human correction in CVAT.
"""

import os
import sys
import glob
import time
import zipfile
import argparse

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import cv2
import torch

cv2.setNumThreads(2)          # keep the laptop cool
torch.set_num_threads(2)

from ultralytics import YOLO

# Fixed 5-class output order for the whole project.
CLASS_ORDER = ["person", "helmet", "no_helmet", "vest", "no_vest"]
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def build_class_map(model_names):
    """Map model class ids -> our canonical 0..4 ids, matched by name.

    model_names is {id: name}. Returns {model_id: canonical_id}. A model class
    whose name is not one of our five is dropped (not written)."""
    canon = {n: i for i, n in enumerate(CLASS_ORDER)}
    mapping = {}
    for mid, name in model_names.items():
        if name in canon:
            mapping[int(mid)] = canon[name]
    return mapping


def find_frames(frames_root):
    """All frame image paths under frames_root (recursive), sorted."""
    paths = []
    for ext in IMAGE_EXTS:
        paths.extend(glob.glob(os.path.join(frames_root, "**", "*" + ext),
                               recursive=True))
    return sorted(set(paths))


def main():
    ap = argparse.ArgumentParser(description="Pre-annotate frames with yolo11m for CVAT.")
    ap.add_argument("--frames", default="data/local/frames",
                    help="Root folder of extracted frames (default data/local/frames).")
    ap.add_argument("--weights", default="weights/yolo11m_best.pt",
                    help="Detector weights (default weights/yolo11m_best.pt).")
    ap.add_argument("--labels-out", default="data/local/labels",
                    help="Where to write YOLO label files (default data/local/labels).")
    ap.add_argument("--zip-out", default="data/local/prelabels_cvat.zip",
                    help="CVAT YOLO 1.1 zip path (default data/local/prelabels_cvat.zip).")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="Detection confidence threshold (default 0.25).")
    ap.add_argument("--pause", type=float, default=2.0,
                    help="Seconds to pause between videos (default 2).")
    args = ap.parse_args()

    if not os.path.isfile(args.weights):
        print(f"Weights not found: {args.weights}")
        sys.exit(1)

    frames = find_frames(args.frames)
    if not frames:
        print(f"No frames found in: {args.frames}")
        sys.exit(1)

    print("=" * 70)
    print(f"PRE-LABELLING {len(frames)} frame(s) with {args.weights} (conf {args.conf})")
    print("=" * 70)

    model = YOLO(args.weights)
    class_map = build_class_map(model.model.names if hasattr(model, "model") else model.names)
    model_names = model.names
    if not class_map:
        print(f"  [warn] model classes {list(model_names.values())} do not match "
              f"{CLASS_ORDER}; no labels will be written.")

    os.makedirs(args.labels_out, exist_ok=True)
    counts = [0] * len(CLASS_ORDER)
    frames_with = 0
    label_entries = []        # (image_path, label_path) for the zip
    current_video = None

    for img_path in frames:
        # per-video subfolder = the frame's parent folder name
        video = os.path.basename(os.path.dirname(img_path))
        if video != current_video:
            if current_video is not None and args.pause > 0:
                time.sleep(args.pause)          # short cool-down between videos
            current_video = video
            print(f"\n  video: {video}")

        res = model.predict(source=img_path, conf=args.conf, device="cpu",
                            verbose=False)[0]

        lines = []
        boxes = res.boxes
        if boxes is not None and len(boxes) > 0:
            cls = boxes.cls.tolist()
            xywhn = boxes.xywhn.tolist()        # normalized cx,cy,w,h
            for c, (cx, cy, w, h) in zip(cls, xywhn):
                cid = class_map.get(int(c))
                if cid is None:
                    continue
                counts[cid] += 1
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        # write label file mirroring the frame's subfolder
        rel = os.path.relpath(img_path, args.frames)
        label_rel = os.path.splitext(rel)[0] + ".txt"
        label_path = os.path.join(args.labels_out, label_rel)
        os.makedirs(os.path.dirname(label_path), exist_ok=True)
        with open(label_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        if lines:
            frames_with += 1
        label_entries.append((img_path, label_path))

    # ---- summary ----
    print("\n" + "-" * 70)
    print(f"  frames with >=1 detection: {frames_with}/{len(frames)}")
    for name, n in zip(CLASS_ORDER, counts):
        print(f"    {name:<10} {n}")

    # ---- build the CVAT YOLO 1.1 zip ----
    os.makedirs(os.path.dirname(args.zip_out) or ".", exist_ok=True)
    train_list = []
    with zipfile.ZipFile(args.zip_out, "w", zipfile.ZIP_DEFLATED) as zf:
        for img_path, label_path in label_entries:
            base = os.path.basename(img_path)                 # already unique
            stem = os.path.splitext(base)[0]
            zf.write(img_path, f"obj_train_data/{base}")
            zf.write(label_path, f"obj_train_data/{stem}.txt")
            train_list.append(f"obj_train_data/{base}")
        zf.writestr("obj.names", "\n".join(CLASS_ORDER) + "\n")
        zf.writestr("obj.data",
                    f"classes = {len(CLASS_ORDER)}\n"
                    "train = data/train.txt\n"
                    "names = data/obj.names\n"
                    "backup = backup/\n")
        zf.writestr("train.txt", "\n".join(train_list) + "\n")

    print("-" * 70)
    print(f"  labels written under: {args.labels_out}")
    print(f"  CVAT zip (YOLO 1.1):  {args.zip_out}")
    print("\nDraft only — correct every box in CVAT.")


if __name__ == "__main__":
    main()
