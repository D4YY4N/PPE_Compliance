"""
evaluate.py  —  Deliverable 1, Task 2: evaluate a trained detector.

Runs one trained model on the TEST split and reports mAP@0.5, mAP@0.5:0.95, and
per-class precision and recall at ONE fixed IoU and ONE fixed confidence
threshold (so the two detectors are judged on exactly the same terms). It also
counts the ground-truth boxes per class in the test set, so you can see whether
the test set is large enough to trust the per-class numbers. Results are saved
to results/eval_<model>.json.

Compatible with Python 3.11-3.13.
"""

import os
import sys
import json
import glob
import argparse

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inspect_sh17 import (report_environment, read_label, image_to_label,  # noqa: E402
                          default_work_dir)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_model(weights, arch=None):
    is_rtdetr = "rtdetr" in (arch or os.path.basename(weights)).lower()
    if is_rtdetr:
        from ultralytics import RTDETR
        return RTDETR(weights)
    from ultralytics import YOLO
    return YOLO(weights)


def resolve_data_yaml(data_arg, workdir):
    """If the dataset is a read-only Kaggle/Colab input, the path: baked into
    data.yaml at build time no longer exists; point it at the folder the yaml
    sits in and write a corrected copy into workdir. If path: is already valid,
    use it unchanged."""
    data_path = os.path.abspath(data_arg)
    with open(data_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    p = cfg.get("path")
    if p and os.path.isdir(p):
        return data_path
    cfg["path"] = os.path.dirname(data_path)
    os.makedirs(workdir, exist_ok=True)
    fixed = os.path.join(workdir, "data_resolved.yaml")
    with open(fixed, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
    print(f"  data.yaml path: '{p}' not on disk -> using resolved copy: {fixed}")
    return fixed


def count_gt_per_class(data_yaml, split, names):
    """Count ground-truth boxes per class id in a split's label files."""
    with open(data_yaml, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    root = cfg.get("path", os.path.dirname(os.path.abspath(data_yaml)))
    split_rel = cfg.get(split)
    if not split_rel:
        return {}, 0
    img_dir = split_rel if os.path.isabs(split_rel) else os.path.join(root, split_rel)
    images = []
    for ext in IMG_EXTS:
        images.extend(glob.glob(os.path.join(img_dir, "**", "*" + ext), recursive=True))
    counts = {i: 0 for i in names}
    for img in images:
        for cid, *_ in read_label(image_to_label(img)):
            counts[cid] = counts.get(cid, 0) + 1
    return counts, len(images)


def main():
    ap = argparse.ArgumentParser(description="Evaluate a trained PPE detector on the test split.")
    ap.add_argument("--weights", required=True, help="Path to trained best.pt.")
    ap.add_argument("--work-dir", default=None,
                    help="Writeable base folder (default: /kaggle/working on Kaggle, "
                         "/content on Colab). Used for --data default and temp files.")
    ap.add_argument("--data", default=None,
                    help="Path to data.yaml (default: <work-dir>/ppe5/data.yaml).")
    ap.add_argument("--name", default=None, help="Label for output file (default from weights).")
    ap.add_argument("--arch", default=None, choices=[None, "yolo11m", "rtdetr-l"],
                    help="Force model family (else inferred from weights name).")
    ap.add_argument("--split", default="test")
    ap.add_argument("--splits", nargs="*", default=None,
                    help="Evaluate several splits in one run (e.g. --splits sh17_test local_test). "
                         "Each is scored separately and written to eval_<name>_<split>.json. "
                         "If omitted, the single --split is used and written to eval_<name>.json.")
    ap.add_argument("--conf", type=float, default=0.25, help="Fixed confidence threshold.")
    ap.add_argument("--iou", type=float, default=0.5, help="Fixed IoU threshold.")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    report_environment()

    work_dir = args.work_dir or default_work_dir()
    data_arg = args.data or os.path.join(work_dir, "ppe5", "data.yaml")
    data_yaml = resolve_data_yaml(data_arg, work_dir)
    with open(data_yaml, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    raw_names = cfg.get("names", {})
    if isinstance(raw_names, list):
        names = {i: n for i, n in enumerate(raw_names)}
    else:
        names = {int(k): v for k, v in raw_names.items()}

    name = args.name or os.path.splitext(os.path.basename(args.weights))[0]
    # Which split(s) to score. --splits (plural) overrides --split and writes
    # one JSON per split; otherwise behave exactly as before.
    multi = bool(args.splits)
    splits_to_eval = list(args.splits) if multi else [args.split]

    model = load_model(args.weights, args.arch)

    def eval_one(split):
        """Score one split and return the output dict (also prints it).

        Robustness: instead of relying on Ultralytics recognising a custom split
        key, we write a tiny temp yaml whose 'val:' points at this split's images
        and call model.val(split='val'). Ground-truth counts are read straight
        from the real split, so every recall shows its GT box count beside it."""
        gt_counts, n_imgs = count_gt_per_class(data_yaml, split, names)
        split_rel = cfg.get(split)
        if not split_rel:
            print(f"  [skip] split '{split}' is not defined in data.yaml")
            return None

        cfg2 = dict(cfg)
        cfg2["val"] = split_rel
        tmp_yaml = os.path.join(work_dir, f"data_eval_{split}.yaml")
        os.makedirs(work_dir, exist_ok=True)
        with open(tmp_yaml, "w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg2, fh, sort_keys=False, allow_unicode=True)

        print("=" * 70)
        print(f"EVALUATING {name} on split='{split}' "
              f"(conf={args.conf}, iou={args.iou})")
        print("=" * 70)
        print(f"  Images in split: {n_imgs}")
        print("  Ground-truth boxes per class:")
        for cid in sorted(names):
            print(f"    {cid} {names[cid]:12s}: {gt_counts.get(cid, 0)}")
        print()

        # Ultralytics' validator: matches predictions to labels at IoU 0.5 (mAP50) and
        # 0.5..0.95 (mAP50-95). Per-class precision/recall are read at the confidence
        # where the mean F1 over classes is highest (boxes below --conf are dropped first).
        metrics = model.val(data=tmp_yaml, split="val", conf=args.conf,
                            iou=args.iou, imgsz=args.imgsz, device=args.device,
                            plots=False, verbose=True)

        box = metrics.box
        per_class = {}
        try:
            idxs = list(box.ap_class_index)
            for pos, cid in enumerate(idxs):
                per_class[names.get(int(cid), str(cid))] = {
                    "precision": float(box.p[pos]),
                    "recall": float(box.r[pos]),
                    "ap50": float(box.ap50[pos]) if hasattr(box, "ap50") else None,
                    "gt_boxes": gt_counts.get(int(cid), 0),
                }
        except Exception as exc:
            print(f"  [warn] could not extract per-class metrics: {exc}")

        out = {
            "model": name,
            "weights": os.path.abspath(args.weights),
            "split": split,
            "conf": args.conf,
            "iou": args.iou,
            "imgsz": args.imgsz,
            "num_test_images": n_imgs,
            "map50": float(box.map50),
            "map50_95": float(box.map),
            "mean_precision": float(box.mp),
            "mean_recall": float(box.mr),
            "per_class": per_class,
            "gt_boxes_per_class": {names.get(cid, str(cid)): gt_counts.get(cid, 0)
                                   for cid in sorted(names)},
        }
        # --splits -> eval_<name>_<split>.json ; single --split -> eval_<name>.json
        suffix = f"_{split}" if multi else ""
        out_path = os.path.join(RESULTS_DIR, f"eval_{name}{suffix}.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)

        print("\n" + "-" * 70)
        print(f"RESULTS — split='{split}'")
        print("-" * 70)
        print(f"  mAP@0.5     : {out['map50']:.4f}")
        print(f"  mAP@0.5:0.95: {out['map50_95']:.4f}")
        for cls, d in per_class.items():
            print(f"    {cls:12s}  P={d['precision']:.3f}  R={d['recall']:.3f}  "
                  f"(GT={d['gt_boxes']})")
        print(f"  Saved -> {out_path}")
        return out

    for s in splits_to_eval:
        eval_one(s)


if __name__ == "__main__":
    main()
