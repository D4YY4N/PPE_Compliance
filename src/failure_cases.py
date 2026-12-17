"""
failure_cases.py  —  find and draw the images where the model fails most.

For every image of a test split it matches predictions to the human labels
(same class, IoU >= 0.5, conf >= 0.25), counts missed boxes (false negatives)
and extra boxes (false positives), and saves the worst images with
    thin white  = human label that was MISSED
    green       = correct prediction
    red         = wrong prediction (false positive)
to results/failure_cases/<split>/, plus a CSV of per-image error counts.

Example:
    python src/failure_cases.py --weights weights/optimized/yolo11m_final_50ep_int8_480_openvino_model ^
        --imgsz 480 --split local_test --top 12

Compatible with Python 3.11+.
"""

import os
import sys
import csv
import glob
import argparse

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import cv2
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppe_core import load_model                             # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def iou(a, b):
    """Intersection-over-union of two (x1, y1, x2, y2) boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def read_labels(path, w, h):
    """YOLO label file (class, centre x/y, width, height, all 0..1) -> pixel boxes."""
    out = []
    if os.path.isfile(path):
        for line in open(path, encoding="utf-8"):
            p = line.split()
            if len(p) >= 5:
                c, x, y, bw, bh = int(p[0]), *map(float, p[1:5])
                out.append((c, ((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h)))
    return out


def match(gt, pred, thr):
    """Greedy per-class matching by confidence. Returns (missed_gt, fp_pred, tp_pred)."""
    used, tp, fp = set(), [], []
    # most confident predictions first; each takes the best unused label of its class
    for c, box, cf in sorted(pred, key=lambda t: -t[2]):
        best, bi = thr, None
        for i, (gc, gb) in enumerate(gt):
            if i in used or gc != c:
                continue
            v = iou(box, gb)
            if v >= best:
                best, bi = v, i
        if bi is None:
            fp.append((c, box, cf))
        else:
            used.add(bi)
            tp.append((c, box, cf))
    missed = [g for i, g in enumerate(gt) if i not in used]
    return missed, fp, tp


def main():
    ap = argparse.ArgumentParser(description="Draw the worst test images.")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=os.path.join(PROJECT_ROOT, "data", "local", "ppe5_local.yaml"))
    ap.add_argument("--split", default="local_test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "results", "failure_cases"))
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.data, encoding="utf-8"))
    names = {int(k): v for k, v in cfg["names"].items()}
    root = cfg["path"]
    model = load_model(args.weights)
    out_dir = os.path.join(args.out, args.split)
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for p in sorted(glob.glob(os.path.join(root, "images", args.split, "*"))):
        img = cv2.imread(p)
        if img is None:
            continue
        h, w = img.shape[:2]
        stem = os.path.splitext(os.path.basename(p))[0]
        gt = read_labels(os.path.join(root, "labels", args.split, stem + ".txt"), w, h)
        r = model.predict(img, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        pred = [(int(c), tuple(b), float(cf)) for b, c, cf in
                zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
        missed, fp, tp = match(gt, pred, args.iou)     # errors in this image
        rows.append({"image": stem, "gt": len(gt), "missed": len(missed), "false_pos": len(fp),
                     "errors": len(missed) + len(fp),
                     "missed_by_class": " ".join(f"{names[c]}" for c, _ in missed),
                     "fp_by_class": " ".join(f"{names[c]}" for c, _, _ in fp),
                     "_draw": (p, missed, fp, tp)})

    rows.sort(key=lambda r: (-r["errors"], r["image"]))     # worst images first
    with open(os.path.join(out_dir, "per_image_errors.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=[k for k in rows[0] if k != "_draw"])
        wr.writeheader()
        for r in rows:
            wr.writerow({k: v for k, v in r.items() if k != "_draw"})

    # draw the worst images: white = missed label, green = correct, red = false box
    for rank, r in enumerate(rows[:args.top], 1):
        p, missed, fp, tp = r["_draw"]
        img = cv2.imread(p)
        t = max(1, img.shape[1] // 400)
        for c, b in missed:
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 255, 255), t)
            cv2.putText(img, "MISSED " + names[c], (int(b[0]), int(b[3]) + 14 * t),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, (255, 255, 255), t)
        for color, items in (((0, 200, 0), tp), ((0, 0, 255), fp)):
            for c, b, cf in items:
                cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), color, t)
                cv2.putText(img, f"{names[c]} {cf:.2f}", (int(b[0]), max(12, int(b[1]) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, color, t)
        cv2.imwrite(os.path.join(out_dir, f"{rank:02d}_{r['image']}.jpg"), img)
        print(f"{rank:2d}. {r['image']:28s} GT={r['gt']:2d} missed={r['missed']} ({r['missed_by_class']})"
              f"  false_pos={r['false_pos']} ({r['fp_by_class']})")
    tot_m = sum(r["missed"] for r in rows)
    tot_f = sum(r["false_pos"] for r in rows)
    print(f"{len(rows)} images: {tot_m} missed boxes, {tot_f} false positives -> {out_dir}")


if __name__ == "__main__":
    main()
