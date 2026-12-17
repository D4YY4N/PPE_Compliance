"""
prelabel.py  —  Deliverable 1: pre-annotations for CVAT (derived negatives).

Usage:
    python src/prelabel.py
    python src/prelabel.py --person-conf 0.4 --gear-conf 0.3 --split data/local/split.json

What it does (one frame at a time, CPU, 2 threads, low heat):
    1. Takes PERSON boxes from a COCO-pretrained yolo11m.pt (conf 0.4) and only
       the POSITIVE gear boxes -- helmet and vest -- from the fine-tuned model
       (conf 0.3). Both go through per-class NMS at IoU 0.5, and a gear box is
       kept only if it sits inside a person box.
    2. Derives the NEGATIVE classes from each person box instead of trusting the
       model: if no helmet overlaps the person's upper 30%, it adds a no_helmet
       box over the head (top 18% of height, central 50% of width); if no vest
       overlaps the person at all, it adds a no_vest box over the upper torso
       (20-60% of height, full width), skipping people under 60 px tall.
    3. Writes one YOLO label file per frame into data/local/labels/ (order
       person, helmet, no_helmet, vest, no_vest) and prints boxes-per-class
       before and after, per train/test split and per video for the test split.

These boxes are a DRAFT -- still correct them in CVAT.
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
POSITIVE_IDS = (HELMET, VEST)
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# ---- geometry of the derived negative boxes (fractions of the person box) ----
HEAD_CHECK_FRAC = 0.30       # test this upper slice of the person for a helmet
NH_TOP_FRAC = 0.18           # no_helmet box height = top 18% of the person
NH_WIDTH_CENTRAL = 0.50      # no_helmet box width = central 50% of the person
NV_TOP_FRAC = 0.20           # no_vest box: from 20% ...
NV_BOT_FRAC = 0.60           # ... to 60% of the person height
MIN_PERSON_PX_FOR_VEST = 60  # skip no_vest on people shorter than this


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


def inter_area(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def ioa_first(a, b):
    """Fraction of box a that lies inside box b."""
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    return (inter_area(a, b) / area_a) if area_a > 0 else 0.0


def nms_per_class(dets, iou_thr):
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


def detect_positives(model, img_path, conf, nms_iou):
    """Helmet + vest boxes from the fine-tuned model (positives only)."""
    res = model.predict(source=img_path, conf=conf, iou=nms_iou,
                        device="cpu", verbose=False)[0]
    names = res.names
    out = []
    if res.boxes is not None:
        for box, c, cf in zip(res.boxes.xyxy.tolist(),
                              res.boxes.cls.tolist(),
                              res.boxes.conf.tolist()):
            name = names[int(c)]
            if name in CLASS_ORDER and CLASS_ORDER.index(name) in POSITIVE_IDS:
                out.append({"cls": CLASS_ORDER.index(name),
                            "box": tuple(box), "conf": float(cf)})
    hw = res.orig_shape  # (h, w)
    return out, (hw[1], hw[0])


def detect_person(model, img_path, conf, nms_iou):
    res = model.predict(source=img_path, conf=conf, iou=nms_iou, classes=[0],
                        device="cpu", verbose=False)[0]
    out = []
    if res.boxes is not None:
        for box, cf in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
            out.append({"cls": PERSON, "box": tuple(box), "conf": float(cf)})
    return out


def derive_negatives(persons, positives):
    """Add no_helmet / no_vest boxes from person boxes (steps 2 & 3)."""
    helmets = [d["box"] for d in positives if d["cls"] == HELMET]
    vests = [d["box"] for d in positives if d["cls"] == VEST]
    out = []
    for p in persons:
        x1, y1, x2, y2 = p["box"]
        H, W = (y2 - y1), (x2 - x1)
        if H <= 0 or W <= 0:
            continue
        # no_helmet: no helmet in the person's upper 30%
        upper = (x1, y1, x2, y1 + HEAD_CHECK_FRAC * H)
        if not any(inter_area(h, upper) > 0 for h in helmets):
            mx = (1.0 - NH_WIDTH_CENTRAL) / 2.0 * W
            out.append({"cls": NO_HELMET, "conf": 1.0,
                        "box": (x1 + mx, y1, x2 - mx, y1 + NH_TOP_FRAC * H)})
        # no_vest: no vest overlapping the person, and person tall enough
        if H >= MIN_PERSON_PX_FOR_VEST and not any(inter_area(v, p["box"]) > 0 for v in vests):
            out.append({"cls": NO_VEST, "conf": 1.0,
                        "box": (x1, y1 + NV_TOP_FRAC * H, x2, y1 + NV_BOT_FRAC * H)})
    return out


def to_yolo_line(d, w_img, h_img):
    x1, y1, x2, y2 = d["box"]
    cx = ((x1 + x2) / 2) / w_img
    cy = ((y1 + y2) / 2) / h_img
    bw = (x2 - x1) / w_img
    bh = (y2 - y1) / h_img
    return f"{d['cls']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def main():
    ap = argparse.ArgumentParser(description="Pre-annotate frames with derived negatives.")
    ap.add_argument("--frames", default="data/local/frames")
    ap.add_argument("--weights", default="weights/yolo11m_final_50ep.pt",
                    help="Fine-tuned detector (helmet/vest positives).")
    ap.add_argument("--coco-weights", default="yolo11m.pt",
                    help="COCO detector for person boxes (auto-downloads).")
    ap.add_argument("--labels-out", default="data/local/labels")
    ap.add_argument("--split", default="data/local/split.json")
    ap.add_argument("--person-conf", type=float, default=0.4)
    ap.add_argument("--gear-conf", type=float, default=0.3)
    ap.add_argument("--nms-iou", type=float, default=0.5)
    ap.add_argument("--contain-ioa", type=float, default=0.5,
                    help="A gear box must have >= this fraction inside a person box.")
    ap.add_argument("--min-px", type=float, default=8.0,
                    help="Drop helmet/vest boxes under this many px wide or high.")
    ap.add_argument("--pause", type=float, default=2.0)
    args = ap.parse_args()

    if not os.path.isfile(args.weights):
        print(f"Weights not found: {args.weights}")
        sys.exit(1)

    frames = find_frames(args.frames)
    if not frames:
        print(f"No frames found in: {args.frames}")
        sys.exit(1)

    vid_split = {}
    if args.split and os.path.isfile(args.split):
        s = json.load(open(args.split, encoding="utf-8"))
        for v in s.get("test", []):
            vid_split[v] = "test"
        for v in s.get("train", []):
            vid_split[v] = "train"

    print("=" * 70)
    print(f"PRE-LABELLING {len(frames)} frame(s): person={args.coco_weights} conf={args.person_conf}, "
          f"helmet/vest={args.weights} conf={args.gear_conf}, negatives=DERIVED")
    print("=" * 70)

    gear_model = YOLO(args.weights)
    print(f"  loading COCO person model ({args.coco_weights}) ...")
    person_model = YOLO(args.coco_weights)

    os.makedirs(args.labels_out, exist_ok=True)
    pv = {}                      # video -> {'before':[5],'after':[5]}
    current_video = None

    for img_path in frames:
        video = os.path.basename(os.path.dirname(img_path))
        pv.setdefault(video, {"before": [0] * 5, "after": [0] * 5})
        if video != current_video:
            if current_video is not None and args.pause > 0:
                time.sleep(args.pause)
            current_video = video
            print(f"  video: {video}  [{vid_split.get(video, 'other')}]")

        persons = detect_person(person_model, img_path, args.person_conf, args.nms_iou)
        positives, (w_img, h_img) = detect_positives(gear_model, img_path,
                                                     args.gear_conf, args.nms_iou)
        for d in persons + positives:            # before = raw model output
            pv[video]["before"][d["cls"]] += 1

        kept = nms_per_class(persons + positives, args.nms_iou)
        persons_clean = [d for d in kept if d["cls"] == PERSON]
        cleaned = []
        for d in kept:
            if d["cls"] in POSITIVE_IDS:
                bx = d["box"]
                if (bx[2] - bx[0]) < args.min_px or (bx[3] - bx[1]) < args.min_px:
                    continue
                if not persons_clean or max(ioa_first(bx, p["box"]) for p in persons_clean) < args.contain_ioa:
                    continue
            cleaned.append(d)

        negatives = derive_negatives(persons_clean,
                                     [d for d in cleaned if d["cls"] in POSITIVE_IDS])
        final = cleaned + negatives
        for d in final:
            pv[video]["after"][d["cls"]] += 1

        rel = os.path.relpath(img_path, args.frames)
        label_path = os.path.join(args.labels_out, os.path.splitext(rel)[0] + ".txt")
        os.makedirs(os.path.dirname(label_path), exist_ok=True)
        with open(label_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(to_yolo_line(d, w_img, h_img) for d in final))

    # ---- report ----
    def split_totals(sp):
        b, a = [0] * 5, [0] * 5
        for v, c in pv.items():
            if vid_split.get(v, "other") == sp:
                b = [x + y for x, y in zip(b, c["before"])]
                a = [x + y for x, y in zip(a, c["after"])]
        return b, a

    def print_block(title, b, a):
        print(f"\n  [{title}]")
        for i, name in enumerate(CLASS_ORDER):
            print(f"    {name:<10} {b[i]:>5}  ->  {a[i]:>5}")
        print(f"    {'TOTAL':<10} {sum(b):>5}  ->  {sum(a):>5}")

    print("\n" + "=" * 70)
    print("BOXES PER CLASS  (before -> after)")
    print("=" * 70)
    for sp in ("train", "test"):
        b, a = split_totals(sp)
        print_block(sp, b, a)

    print("\n" + "-" * 70)
    print("PER VIDEO (test split)")
    print("-" * 70)
    for v in [v for v in pv if vid_split.get(v) == "test"]:
        print_block(v, pv[v]["before"], pv[v]["after"])

    print(f"\n  labels written under: {args.labels_out}")
    print("\nDraft only -- correct the rest in CVAT.")


if __name__ == "__main__":
    main()
