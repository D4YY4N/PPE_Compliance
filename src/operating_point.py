"""
operating_point.py  —  recall and precision at the confidence thresholds the
pipeline really uses (not Ultralytics' best-F1 point that evaluate.py reports).

The live pipeline keeps person boxes from conf 0.10 (ByteTrack needs weak boxes)
and helmet/vest boxes from conf 0.30. This script scores one model on a test split
at those thresholds: a prediction is correct if it overlaps a human label of the
same class with IoU >= 0.5 (each label can be matched once).

Example:
    python src/operating_point.py --weights weights/optimized/yolo11m_final_50ep_int8_480_openvino_model ^
        --imgsz 480 --splits sh17_test local_test

Results: results/operating_point_<name>.json. Compatible with Python 3.11+.
"""

import os
import sys
import glob
import json
import argparse
from collections import Counter

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import cv2
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppe_core import load_model                             # noqa: E402
from failure_cases import read_labels, match                # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description="Recall/precision at the pipeline's thresholds.")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=os.path.join(PROJECT_ROOT, "data", "local", "ppe5_local.yaml"))
    ap.add_argument("--splits", nargs="+", default=["sh17_test", "local_test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--person-conf", type=float, default=0.10)
    ap.add_argument("--ppe-conf", type=float, default=0.30)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.data, encoding="utf-8"))
    names = {int(k): v for k, v in cfg["names"].items()}
    person_id = next(k for k, v in names.items() if v == "person")
    model = load_model(args.weights)
    name = args.name or os.path.basename(args.weights.rstrip("/\\")).replace(".pt", "")
    out = {"weights": os.path.abspath(args.weights), "imgsz": args.imgsz,
           "person_conf": args.person_conf, "ppe_conf": args.ppe_conf, "iou": args.iou,
           "splits": {}}

    for split in args.splits:
        tp, fn, fp = Counter(), Counter(), Counter()
        files = sorted(glob.glob(os.path.join(cfg["path"], "images", split, "*")))
        for p in files:
            img = cv2.imread(p)
            if img is None:
                continue
            h, w = img.shape[:2]
            stem = os.path.splitext(os.path.basename(p))[0]
            gt = read_labels(os.path.join(cfg["path"], "labels", split, stem + ".txt"), w, h)
            r = model.predict(img, conf=min(args.person_conf, args.ppe_conf), imgsz=args.imgsz,
                              verbose=False)[0]
            # keep each box only if it passes ITS class's threshold, like the pipeline
            pred = [(int(c), tuple(b), float(cf)) for b, c, cf in
                    zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())
                    if cf >= (args.person_conf if int(c) == person_id else args.ppe_conf)]
            missed, false_pos, correct = match(gt, pred, args.iou)
            tp.update(c for c, _, _ in correct)
            fn.update(c for c, _ in missed)
            fp.update(c for c, _, _ in false_pos)
        per = {}
        for cid, cname in names.items():
            gt_n = tp[cid] + fn[cid]
            per[cname] = {"recall": round(tp[cid] / gt_n, 3) if gt_n else None,
                          "precision": round(tp[cid] / (tp[cid] + fp[cid]), 3)
                          if tp[cid] + fp[cid] else None,
                          "gt_boxes": gt_n}
        out["splits"][split] = {"images": len(files), "per_class": per}
        line = "  ".join(f"{k}: R={v['recall']} P={v['precision']}" for k, v in per.items())
        print(f"[{split}] {line}", flush=True)

    path = os.path.join(PROJECT_ROOT, "results", f"operating_point_{name}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"Saved -> {path}")


if __name__ == "__main__":
    main()
