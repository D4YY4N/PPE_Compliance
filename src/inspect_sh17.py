"""
inspect_sh17.py  —  Deliverable 1, Task 1 (Dataset preparation): SH17 inspection.

Usage:
    python src/inspect_sh17.py <path-to-SH17-dataset>

What it does:
    1. Prints the hardware and library versions in use.
    2. Finds the dataset's YAML, prints the full class list with IDs.
    3. Counts images per split and instances per class (overall and per split).
    4. Draws 20 random images with their boxes + class names into results/sh17_samples/.
    5. Saves every number to results/ (CSV + JSON).

The dataset is expected in standard Ultralytics/YOLO layout: a data.yaml
describing class names and train/val/test image folders, with matching
label .txt files in a sibling 'labels' folder.
"""

import sys
import os
import io
import json
import glob
import random
import argparse
import platform
from datetime import datetime, timezone

# Make stdout UTF-8 so unicode class names never crash on Windows consoles.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import yaml
import numpy as np
import cv2

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Project paths (this file lives in <project>/src/).
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
SAMPLES_DIR = os.path.join(RESULTS_DIR, "sh17_samples")

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


# --------------------------------------------------------------------------- #
# 1. Hardware + library versions
# --------------------------------------------------------------------------- #
def report_environment():
    info = {}
    info["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    info["random_seed"] = SEED
    info["python_version"] = platform.python_version()
    info["platform"] = platform.platform()
    info["processor"] = platform.processor() or "unknown"
    info["cpu_count"] = os.cpu_count()

    # Library versions (import lazily so a missing one is reported, not fatal).
    for mod_name, key in [("numpy", "numpy"), ("cv2", "opencv"),
                          ("yaml", "pyyaml"), ("torch", "torch"),
                          ("torchvision", "torchvision"),
                          ("ultralytics", "ultralytics")]:
        try:
            mod = __import__(mod_name)
            info[f"{key}_version"] = getattr(mod, "__version__", "unknown")
        except Exception as exc:
            info[f"{key}_version"] = f"not available ({exc})"

    # GPU / CUDA availability via torch.
    try:
        import torch
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_count"] = torch.cuda.device_count()
        else:
            info["gpu_name"] = None
            info["gpu_count"] = 0
    except Exception as exc:
        info["cuda_available"] = f"unknown ({exc})"

    print("=" * 70)
    print("HARDWARE AND LIBRARY VERSIONS")
    print("=" * 70)
    for k, v in info.items():
        print(f"  {k:22s}: {v}")
    print()
    return info


# --------------------------------------------------------------------------- #
# 2. Locate and parse the dataset YAML
# --------------------------------------------------------------------------- #
def find_yaml(dataset_path):
    """Return the path to the dataset's YAML file."""
    if os.path.isfile(dataset_path) and dataset_path.endswith((".yaml", ".yml")):
        return dataset_path
    # Prefer a file literally called data.yaml, else the first *.yaml found.
    candidates = []
    for pat in ("data.yaml", "data.yml", "*.yaml", "*.yml"):
        candidates.extend(sorted(glob.glob(os.path.join(dataset_path, pat))))
    if not candidates:
        # search one level down too
        for pat in ("*/data.yaml", "*/*.yaml", "*/*.yml"):
            candidates.extend(sorted(glob.glob(os.path.join(dataset_path, pat))))
    if not candidates:
        raise FileNotFoundError(
            f"No YAML (data.yaml) found under: {dataset_path}")
    return candidates[0]


def parse_names(raw_names):
    """Normalise the 'names' field (list or dict) to {id: name}."""
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    if isinstance(raw_names, list):
        return {i: str(v) for i, v in enumerate(raw_names)}
    raise ValueError(f"Unexpected 'names' format: {type(raw_names)}")


def resolve_split_dir(yaml_dir, root, value):
    """Resolve a split entry from the YAML to an absolute path."""
    if value is None:
        return None
    # Join with 'path' root if given, else relative to the yaml's folder.
    base = root if root else yaml_dir
    if os.path.isabs(value):
        cand = value
    else:
        cand = os.path.join(base, value)
        if not os.path.exists(cand):
            cand = os.path.join(yaml_dir, value)
    return os.path.normpath(cand)


# --------------------------------------------------------------------------- #
# 3. Collect images and labels
# --------------------------------------------------------------------------- #
def list_images(split_path):
    """Return a list of image file paths for a split (dir or .txt list)."""
    if split_path is None or not os.path.exists(split_path):
        return []
    if os.path.isfile(split_path) and split_path.endswith(".txt"):
        with open(split_path, "r", encoding="utf-8") as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
        base = os.path.dirname(split_path)
        return [ln if os.path.isabs(ln) else os.path.normpath(os.path.join(base, ln))
                for ln in lines]
    imgs = []
    for ext in IMG_EXTS:
        imgs.extend(glob.glob(os.path.join(split_path, "**", "*" + ext),
                              recursive=True))
    return sorted(imgs)


def image_to_label(img_path):
    """Map an image path to its YOLO label .txt path (images/ -> labels/)."""
    p = img_path.replace("\\", "/")
    if "/images/" in p:
        p = p.replace("/images/", "/labels/", 1)
    elif "/images" in p:
        p = p.replace("/images", "/labels", 1)
    else:
        p = os.path.join(os.path.dirname(img_path), os.path.basename(img_path))
    root, _ = os.path.splitext(p)
    return os.path.normpath(root + ".txt")


def read_label(label_path):
    """Read a YOLO label file -> list of (class_id, cx, cy, w, h) normalised."""
    rows = []
    if not os.path.isfile(label_path):
        return rows
    with open(label_path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            cx, cy, w, h = (float(x) for x in parts[1:5])
            rows.append((cid, cx, cy, w, h))
    return rows


# --------------------------------------------------------------------------- #
# 4. Draw sample images
# --------------------------------------------------------------------------- #
def color_for(class_id):
    """Deterministic BGR colour per class id."""
    rng = random.Random(1000 + class_id)
    return (rng.randint(40, 255), rng.randint(40, 255), rng.randint(40, 255))


def draw_samples(all_images, names, n=20):
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    # Prefer images that actually have labels, so boxes are visible.
    labelled = [p for p in all_images if os.path.isfile(image_to_label(p))]
    pool = labelled if labelled else all_images
    picks = random.sample(pool, min(n, len(pool)))

    saved = []
    for idx, img_path in enumerate(picks, 1):
        img = cv2.imread(img_path)
        if img is None:
            continue
        H, W = img.shape[:2]
        for cid, cx, cy, bw, bh in read_label(image_to_label(img_path)):
            x1 = int((cx - bw / 2) * W); y1 = int((cy - bh / 2) * H)
            x2 = int((cx + bw / 2) * W); y2 = int((cy + bh / 2) * H)
            col = color_for(cid)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            label = names.get(cid, str(cid))
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), col, -1)
            cv2.putText(img, label, (x1 + 2, max(10, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        out = os.path.join(SAMPLES_DIR, f"sample_{idx:02d}.jpg")
        cv2.imwrite(out, img)
        saved.append(os.path.basename(out))
    return saved


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Inspect the SH17 PPE dataset.")
    ap.add_argument("dataset_path", help="Path to the SH17 dataset (folder or data.yaml).")
    ap.add_argument("--num-samples", type=int, default=20,
                    help="How many annotated sample images to draw (default 20).")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    env = report_environment()

    # ---- parse yaml ----
    yaml_path = find_yaml(args.dataset_path)
    yaml_dir = os.path.dirname(os.path.abspath(yaml_path))
    with open(yaml_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    names = parse_names(cfg.get("names"))
    root = cfg.get("path")
    if root and not os.path.isabs(root):
        root = os.path.normpath(os.path.join(yaml_dir, root))

    print("=" * 70)
    print(f"DATASET YAML: {yaml_path}")
    print("=" * 70)
    print(f"  Declared class count (nc): {cfg.get('nc', len(names))}")
    print(f"  Classes found: {len(names)}")
    print("  Class list (id: name):")
    for cid in sorted(names):
        print(f"    {cid:3d}: {names[cid]}")
    print()

    # ---- gather splits ----
    split_keys = [k for k in ("train", "val", "valid", "test") if k in cfg]
    per_split = {}
    class_counts = {cid: 0 for cid in names}
    per_split_class = {}
    all_images = []

    for key in split_keys:
        split_path = resolve_split_dir(yaml_dir, root, cfg.get(key))
        images = list_images(split_path)
        all_images.extend(images)
        inst = 0
        labels_present = 0
        sc = {cid: 0 for cid in names}
        for img in images:
            lp = image_to_label(img)
            if os.path.isfile(lp):
                labels_present += 1
            for cid, *_ in read_label(lp):
                inst += 1
                class_counts[cid] = class_counts.get(cid, 0) + 1
                sc[cid] = sc.get(cid, 0) + 1
        per_split[key] = {
            "resolved_path": split_path,
            "image_count": len(images),
            "images_with_labels": labels_present,
            "instance_count": inst,
        }
        per_split_class[key] = sc

    print("=" * 70)
    print("IMAGE COUNTS PER SPLIT")
    print("=" * 70)
    for key, d in per_split.items():
        print(f"  {key:6s}: {d['image_count']:7d} images  "
              f"({d['images_with_labels']} with labels, "
              f"{d['instance_count']} instances)")
    total_images = sum(d["image_count"] for d in per_split.values())
    total_inst = sum(d["instance_count"] for d in per_split.values())
    print(f"  {'TOTAL':6s}: {total_images:7d} images, {total_inst} instances")
    print()

    print("=" * 70)
    print("INSTANCE COUNTS PER CLASS (all splits)")
    print("=" * 70)
    for cid in sorted(names):
        n = class_counts.get(cid, 0)
        pct = (100.0 * n / total_inst) if total_inst else 0.0
        print(f"    {cid:3d}  {names[cid]:22s}: {n:8d}  ({pct:5.2f}%)")
    print()

    # ---- draw samples ----
    print("=" * 70)
    print(f"DRAWING {args.num_samples} RANDOM ANNOTATED SAMPLES")
    print("=" * 70)
    saved = draw_samples(all_images, names, n=args.num_samples)
    print(f"  Saved {len(saved)} images to: {SAMPLES_DIR}")
    print()

    # ---- save every number to results/ ----
    # Per-class CSV
    class_csv = os.path.join(RESULTS_DIR, "sh17_class_counts.csv")
    with open(class_csv, "w", encoding="utf-8") as fh:
        fh.write("class_id,class_name,instance_count,percent_of_total\n")
        for cid in sorted(names):
            n = class_counts.get(cid, 0)
            pct = (100.0 * n / total_inst) if total_inst else 0.0
            fh.write(f"{cid},{names[cid]},{n},{pct:.4f}\n")

    # Per-split CSV
    split_csv = os.path.join(RESULTS_DIR, "sh17_split_counts.csv")
    with open(split_csv, "w", encoding="utf-8") as fh:
        fh.write("split,image_count,images_with_labels,instance_count\n")
        for key, d in per_split.items():
            fh.write(f"{key},{d['image_count']},{d['images_with_labels']},{d['instance_count']}\n")
        fh.write(f"TOTAL,{total_images},,{total_inst}\n")

    # Full JSON summary
    summary = {
        "environment": env,
        "yaml_path": yaml_path,
        "classes": {str(cid): names[cid] for cid in sorted(names)},
        "num_classes": len(names),
        "per_split": per_split,
        "class_counts": {str(cid): class_counts.get(cid, 0) for cid in sorted(names)},
        "per_split_class_counts": {
            k: {str(cid): v[cid] for cid in sorted(names)} for k, v in per_split_class.items()
        },
        "totals": {"images": total_images, "instances": total_inst},
        "sample_images": saved,
    }
    json_path = os.path.join(RESULTS_DIR, "sh17_summary.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print("=" * 70)
    print("SAVED NUMBERS TO results/")
    print("=" * 70)
    print(f"  {class_csv}")
    print(f"  {split_csv}")
    print(f"  {json_path}")
    print(f"  {SAMPLES_DIR}/  (annotated samples)")
    print("\nDone.")


if __name__ == "__main__":
    main()
