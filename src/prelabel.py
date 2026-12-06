"""
prelabel.py  —  Deliverable 1, Stage 2/3: cleaner pre-annotations for CVAT.

Usage:
    python src/prelabel.py
    python src/prelabel.py --conf 0.4 --split data/local/split.json

What it does (one frame at a time, CPU, 2 threads, low heat):
    1. Runs the fine-tuned yolo11m detector for GEAR classes (helmet,
       no_helmet, vest, no_vest) and a COCO-pretrained yolo11m.pt for PERSON
       boxes only -- the COCO person boxes are more accurate, so they replace
       the fine-tuned model's person boxes.
    2. Cleans the boxes: per-class NMS at IoU 0.5 (removes stacked duplicates),
       drops any no_helmet overlapping a helmet (and no_vest overlapping a vest)
       by IoU >= 0.3, drops any gear box not inside a person box, and drops any
       box under 8 px wide or high.
    3. Writes one YOLO label file per frame into data/local/labels/ (fixed order
       person, helmet, no_helmet, vest, no_vest) and prints boxes-per-class
       BEFORE and AFTER cleaning, per train/test split (from split.json).

These boxes are a DRAFT -- still correct them in CVAT, just far fewer now.
"""

import os
import sys
import glob
import json
import time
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

CLASS_ORDER = ["person", "helmet", "no_helmet", "vest", "no_vest"]
PERSON, HELMET, NO_HELMET, VEST, NO_VEST = 0, 1, 2, 3, 4
GEAR_IDS = (HELMET, NO_HELMET, VEST, NO_VEST)
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


# --------------------------------------------------------------------------- #
# Geometry (boxes are pixel xyxy tuples)
# --------------------------------------------------------------------------- #
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def ioa_first(a, b):
    """Intersection over area of the FIRST box (how much of a is inside b)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    return (inter / area_a) if area_a > 0 else 0.0


def nms_per_class(dets, iou_thr):
    """Greedy per-class NMS. dets: list of dicts with 'cls','box','conf'."""
    keep = []
    for cid in set(d["cls"] for d in dets):
        group = sorted([d for d in dets if d["cls"] == cid],
                       key=lambda d: d["conf"], reverse=True)
        kept = []
        for d in group:
            if all(iou(d["box"], k["box"]) < iou_thr for k in kept):
                kept.append(d)
        keep.extend(kept)
    return keep


# --------------------------------------------------------------------------- #
def find_frames(frames_root):
    paths = []
    for ext in IMAGE_EXTS:
        paths.extend(glob.glob(os.path.join(frames_root, "**", "*" + ext),
                               recursive=True))
    return sorted(set(paths))


def detect_gear(model, img_path, conf, nms_iou):
    """Gear boxes from the fine-tuned model (drops its person boxes)."""
    res = model.predict(source=img_path, conf=conf, iou=nms_iou,
                        device="cpu", verbose=False)[0]
    names = res.names
    out = []
    if res.boxes is not None:
        for box, c, cf in zip(res.boxes.xyxy.tolist(),
                              res.boxes.cls.tolist(),
                              res.boxes.conf.tolist()):
            name = names[int(c)]
            if name in CLASS_ORDER and CLASS_ORDER.index(name) in GEAR_IDS:
                out.append({"cls": CLASS_ORDER.index(name),
                            "box": tuple(box), "conf": float(cf)})
    hw = res.orig_shape  # (h, w)
    return out, (hw[1], hw[0])


def detect_person(model, img_path, conf, nms_iou):
    """Person boxes from the COCO model (class 0 only)."""
    res = model.predict(source=img_path, conf=conf, iou=nms_iou, classes=[0],
                        device="cpu", verbose=False)[0]
    out = []
    if res.boxes is not None:
        for box, cf in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
            out.append({"cls": PERSON, "box": tuple(box), "conf": float(cf)})
    return out


def clean(dets, suppress_iou, contain_ioa, min_px):
    """Apply steps 4 & 5. dets already NMS'd. Returns kept list."""
    persons = [d for d in dets if d["cls"] == PERSON]
    helmets = [d for d in dets if d["cls"] == HELMET]
    vests = [d for d in dets if d["cls"] == VEST]
    kept = []
    for d in dets:
        box = d["box"]
        # min-size filter (all classes)
        if (box[2] - box[0]) < min_px or (box[3] - box[1]) < min_px:
            continue
        if d["cls"] == NO_HELMET and any(iou(box, h["box"]) >= suppress_iou for h in helmets):
            continue
        if d["cls"] == NO_VEST and any(iou(box, v["box"]) >= suppress_iou for v in vests):
            continue
        # gear must sit inside a person box
        if d["cls"] in GEAR_IDS:
            if not persons or max(ioa_first(box, p["box"]) for p in persons) < contain_ioa:
                continue
        kept.append(d)
    return kept


def to_yolo_line(d, w_img, h_img):
    x1, y1, x2, y2 = d["box"]
    cx = ((x1 + x2) / 2) / w_img
    cy = ((y1 + y2) / 2) / h_img
    bw = (x2 - x1) / w_img
    bh = (y2 - y1) / h_img
    return f"{d['cls']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def main():
    ap = argparse.ArgumentParser(description="Clean pre-annotations for CVAT.")
    ap.add_argument("--frames", default="data/local/frames")
    ap.add_argument("--weights", default="weights/yolo11m_best.pt",
                    help="Fine-tuned detector (gear classes).")
    ap.add_argument("--coco-weights", default="yolo11m.pt",
                    help="COCO-pretrained detector for person boxes (auto-downloads).")
    ap.add_argument("--labels-out", default="data/local/labels")
    ap.add_argument("--split", default="data/local/split.json",
                    help="Optional: tag counts per train/test split.")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--nms-iou", type=float, default=0.5)
    ap.add_argument("--suppress-iou", type=float, default=0.3,
                    help="Drop no_* box overlapping its positive by >= this IoU.")
    ap.add_argument("--contain-ioa", type=float, default=0.5,
                    help="Gear box must have >= this fraction inside a person box.")
    ap.add_argument("--min-px", type=float, default=8.0)
    ap.add_argument("--pause", type=float, default=2.0)
    args = ap.parse_args()

    for p in (args.weights,):
        if not os.path.isfile(p):
            print(f"Weights not found: {p}")
            sys.exit(1)

    frames = find_frames(args.frames)
    if not frames:
        print(f"No frames found in: {args.frames}")
        sys.exit(1)

    # video -> split lookup
    vid_split = {}
    if args.split and os.path.isfile(args.split):
        s = json.load(open(args.split, encoding="utf-8"))
        for v in s.get("test", []):
            vid_split[v] = "test"
        for v in s.get("train", []):
            vid_split[v] = "train"

    print("=" * 70)
    print(f"PRE-LABELLING {len(frames)} frame(s): gear={args.weights} conf={args.conf}, "
          f"person={args.coco_weights}")
    print("=" * 70)

    gear_model = YOLO(args.weights)
    print(f"  loading COCO person model ({args.coco_weights}) ...")
    person_model = YOLO(args.coco_weights)

    os.makedirs(args.labels_out, exist_ok=True)
    # counts[split][stage][cls]
    counts = {sp: {"before": [0] * 5, "after": [0] * 5} for sp in ("train", "test", "other")}
    current_video = None

    for img_path in frames:
        video = os.path.basename(os.path.dirname(img_path))
        sp = vid_split.get(video, "other")
        if video != current_video:
            if current_video is not None and args.pause > 0:
                time.sleep(args.pause)
            current_video = video
            print(f"  video: {video}  [{sp}]")

        gear, (w_img, h_img) = detect_gear(gear_model, img_path, args.conf, args.nms_iou)
        persons = detect_person(person_model, img_path, args.conf, args.nms_iou)
        raw = persons + gear
        for d in raw:
            counts[sp]["before"][d["cls"]] += 1

        kept = nms_per_class(raw, args.nms_iou)
        kept = clean(kept, args.suppress_iou, args.contain_ioa, args.min_px)
        for d in kept:
            counts[sp]["after"][d["cls"]] += 1

        rel = os.path.relpath(img_path, args.frames)
        label_path = os.path.join(args.labels_out, os.path.splitext(rel)[0] + ".txt")
        os.makedirs(os.path.dirname(label_path), exist_ok=True)
        with open(label_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(to_yolo_line(d, w_img, h_img) for d in kept))

    # ---- report: boxes per class, before -> after, per split ----
    print("\n" + "=" * 70)
    print("BOXES PER CLASS  (before cleaning -> after cleaning)")
    print("=" * 70)
    for sp in ("train", "test", "other"):
        b, a = counts[sp]["before"], counts[sp]["after"]
        if sum(b) == 0 and sum(a) == 0:
            continue
        print(f"\n  [{sp}]")
        for i, name in enumerate(CLASS_ORDER):
            print(f"    {name:<10} {b[i]:>5}  ->  {a[i]:>5}")
        print(f"    {'TOTAL':<10} {sum(b):>5}  ->  {sum(a):>5}")

    print(f"\n  labels written under: {args.labels_out}")
    print("\nDraft only -- correct the rest in CVAT.")


if __name__ == "__main__":
    main()
