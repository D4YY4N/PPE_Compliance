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

# Bundled SH17 class names (authors' sh17.yaml order) — used by default.
DEFAULT_NAMES_FILE = os.path.join(PROJECT_ROOT, "data", "sh17_names.txt")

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
    """Return the path to a dataset YAML file, or None if there isn't one.
    SH17 may ship without a data.yaml, so this is not fatal."""
    if os.path.isfile(dataset_path) and dataset_path.endswith((".yaml", ".yml")):
        return dataset_path
    search_root = dataset_path
    if os.path.isfile(search_root):
        search_root = os.path.dirname(search_root)
    candidates = []
    for pat in ("data.yaml", "data.yml", "*.yaml", "*.yml",
                "*/data.yaml", "*/*.yaml", "*/*.yml"):
        candidates.extend(sorted(glob.glob(os.path.join(search_root, pat))))
    return candidates[0] if candidates else None


def find_names_file(dataset_root):
    """Look for a class-names list shipped with the dataset: classes.txt,
    obj.names, *.names, classes.names (one class name per line, id = line no).
    Returns (path, {id: name}) or (None, None)."""
    patterns = ("classes.txt", "obj.names", "classes.names", "names.txt", "*.names")
    for pat in patterns:
        for depth in ("", "*/", "*/*/"):
            for p in sorted(glob.glob(os.path.join(dataset_root, depth + pat))):
                try:
                    with open(p, "r", encoding="utf-8") as fh:
                        lines = [ln.strip() for ln in fh if ln.strip()]
                except OSError:
                    continue
                if lines:
                    return p, {i: lines[i] for i in range(len(lines))}
    return None, None


def print_tree(root, max_depth=3, max_entries=25):
    """Print the folder tree under `root` down to max_depth levels."""
    root = os.path.abspath(root)
    base_depth = root.rstrip(os.sep).count(os.sep)
    for cur, dirs, files in os.walk(root):
        depth = cur.rstrip(os.sep).count(os.sep) - base_depth
        if depth > max_depth:
            dirs[:] = []
            continue
        indent = "  " * depth
        print(f"{indent}{os.path.basename(cur) or cur}/")
        if depth == max_depth:
            dirs[:] = []
        shown = sorted(files)[:max_entries]
        for f in shown:
            print(f"{indent}  {f}")
        if len(files) > max_entries:
            print(f"{indent}  ... (+{len(files) - max_entries} more files)")
        dirs.sort()


def resolve_names(args, dataset_root, yaml_names, yaml_path, seen_ids):
    """Decide the {id: name} map and where it came from.
    Priority: --names > --names-file > yaml names > shipped names file >
    numeric fallback (ids seen in the labels). Returns (names, source, fallback)."""
    if args.names:
        parts = [p.strip() for p in args.names.split(",") if p.strip()]
        return {i: parts[i] for i in range(len(parts))}, "--names argument", False
    if args.names_file:
        with open(args.names_file, "r", encoding="utf-8") as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
        return ({i: lines[i] for i in range(len(lines))},
                f"--names-file {args.names_file}", False)
    # Bundled SH17 names (default), unless the user disables it.
    if not args.no_default_names and os.path.isfile(DEFAULT_NAMES_FILE):
        with open(DEFAULT_NAMES_FILE, "r", encoding="utf-8") as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
        if lines:
            return ({i: lines[i] for i in range(len(lines))},
                    f"bundled default ({DEFAULT_NAMES_FILE})", False)
    if yaml_names:
        return dict(yaml_names), f"data.yaml ({yaml_path})", False
    npath, nmap = find_names_file(dataset_root)
    if nmap:
        return nmap, f"names file shipped with dataset ({npath})", False
    return ({cid: str(cid) for cid in sorted(seen_ids)},
            "numeric IDs from label files (no names shipped or supplied)", True)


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
def _resolve_listed_image(line, base):
    """Resolve one line of a *_files.txt list to a real image path.
    Handles absolute paths, paths relative to the list's folder, a bare
    filename (look in <base>/images/), and an 'images/...'-prefixed path."""
    line = line.strip().replace("\\", "/")
    candidates = []
    if os.path.isabs(line):
        candidates.append(line)
    candidates.append(os.path.join(base, line))                      # as-is
    candidates.append(os.path.join(base, "images", os.path.basename(line)))
    candidates.append(os.path.join(base, "images", line))
    for c in candidates:
        if os.path.isfile(c):
            return os.path.normpath(c)
    # Nothing existed; return the most likely intended path for reporting.
    return os.path.normpath(candidates[1])


def list_images(split_path):
    """Return a list of image file paths for a split (dir or .txt list)."""
    if split_path is None or not os.path.exists(split_path):
        return []
    if os.path.isfile(split_path) and split_path.endswith(".txt"):
        with open(split_path, "r", encoding="utf-8") as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
        base = os.path.dirname(split_path)
        return [_resolve_listed_image(ln, base) for ln in lines]
    imgs = []
    for ext in IMG_EXTS:
        imgs.extend(glob.glob(os.path.join(split_path, "**", "*" + ext),
                              recursive=True))
    return sorted(imgs)


def default_work_dir():
    """Default writeable work folder: Kaggle's /kaggle/working if present, else
    Colab's /content, else the current directory (local runs). Scripts use this
    when --work-dir is not given, so the same code runs on Kaggle and Colab."""
    for d in ("/kaggle/working", "/content"):
        if os.path.isdir(d):
            return d
    return os.getcwd()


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


def _dedup(paths):
    out = []
    for p in paths:
        if p and p not in out:
            out.append(p)
    return out


def detect_splits(dataset_root, yaml_dir, root, cfg):
    """Find the dataset splits across the two SH17 layouts.

    Returns (splits, description) where splits = {split_name: [image paths]}.
    Tries, in order:
      (0) train/val/test entries declared in data.yaml,
      (A) images/<split> folders (train/val split into subfolders),
      (B) <split>_files.txt lists (flat folders + train_files.txt/val_files.txt).
    Returns ({}, None) if none of them matched.
    """
    def norm(k):
        return "val" if k in ("val", "valid") else k

    # (0) data.yaml-declared splits
    splits = {}
    for key in ("train", "val", "valid", "test"):
        val = cfg.get(key)
        if val:
            imgs = list_images(resolve_split_dir(yaml_dir, root, val))
            if imgs:
                splits[norm(key)] = imgs
    if splits:
        return splits, "data.yaml train/val entries"

    # Search the given roots AND their immediate subfolders (the dataset may
    # sit one level below the path you pass, e.g. .../mugheesahmad/SH17/).
    subdirs = []
    for b in (dataset_root, root, yaml_dir):
        if b and os.path.isdir(b):
            for name in sorted(os.listdir(b)):
                sub = os.path.join(b, name)
                if os.path.isdir(sub):
                    subdirs.append(sub)
    bases = _dedup([root, yaml_dir, dataset_root] + subdirs)

    # (A) images/<split> folders
    for base in bases:
        found = {}
        for key in ("train", "val", "valid", "test"):
            imgs = list_images(os.path.join(base, "images", key))
            if imgs:
                found[norm(key)] = imgs
        if found:
            return found, "images/<split> folders under " + base

    # (B) <split>_files.txt lists
    for base in bases:
        found = {}
        for key, fname in (("train", "train_files.txt"),
                           ("val", "val_files.txt"),
                           ("val", "valid_files.txt"),
                           ("test", "test_files.txt")):
            fp = os.path.join(base, fname)
            if os.path.isfile(fp):
                imgs = list_images(fp)
                if imgs:
                    found[key] = imgs
        if found:
            return found, "*_files.txt lists under " + base

    return {}, None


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
    ap.add_argument("dataset_path",
                    help="Path to the SH17 dataset root (folder with images/labels), "
                         "or a data.yaml.")
    ap.add_argument("--num-samples", type=int, default=20,
                    help="How many annotated sample images to draw (default 20).")
    ap.add_argument("--names", default=None,
                    help="Comma-separated class names in id order, e.g. "
                         "\"person,head,...\" (overrides any shipped names).")
    ap.add_argument("--names-file", default=None,
                    help="Text file with one class name per line (id = line number).")
    ap.add_argument("--no-default-names", action="store_true",
                    help="Ignore the bundled data/sh17_names.txt and use yaml/"
                         "shipped names or numeric IDs instead.")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    env = report_environment()

    # ---- optional yaml (SH17 may ship without one) ----
    yaml_path = find_yaml(args.dataset_path)
    yaml_names = {}
    root = None
    yaml_dir = None
    cfg = {}
    if yaml_path:
        yaml_dir = os.path.dirname(os.path.abspath(yaml_path))
        try:
            with open(yaml_path, "r", encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh) or {}
        except Exception as exc:
            print(f"  [warn] could not read {yaml_path}: {exc}")
        if cfg.get("names") is not None:
            try:
                yaml_names = parse_names(cfg.get("names"))
            except Exception:
                yaml_names = {}
        root = cfg.get("path")
        if root and not os.path.isabs(root):
            root = os.path.normpath(os.path.join(yaml_dir, root))

    # ---- dataset root ----
    dataset_root = args.dataset_path
    if os.path.isfile(dataset_root):
        dataset_root = os.path.dirname(dataset_root)
    dataset_root = os.path.abspath(dataset_root)
    if yaml_dir is None:
        yaml_dir = dataset_root

    print("=" * 70)
    print("DATASET")
    print("=" * 70)
    print(f"  Root: {dataset_root}")
    print(f"  YAML: {yaml_path if yaml_path else 'none found (OK — SH17 may not ship one)'}")
    print()

    # ---- detect layout (no yaml required) ----
    splits, layout_desc = detect_splits(dataset_root, yaml_dir, root, cfg)
    if not splits:
        print("=" * 70)
        print("ERROR: could not recognise the dataset layout. I will not guess.")
        print("=" * 70)
        if not os.path.isdir(dataset_root):
            print(f"  The path you gave does not exist:\n    {dataset_root}")
            anc = dataset_root
            while anc and not os.path.isdir(anc) and os.path.dirname(anc) != anc:
                anc = os.path.dirname(anc)
            if anc and os.path.isdir(anc):
                print(f"\n  Nearest existing folder: {anc}")
                try:
                    for e in sorted(os.listdir(anc))[:40]:
                        print(f"    - {e}")
                except OSError:
                    pass
        else:
            print("  I looked for, but did not find, any of:")
            print("    (0) train/val entries in a data.yaml pointing to real images")
            print("    (A) images/train + images/val folders")
            print("    (B) train_files.txt + val_files.txt lists")
            print(f"\n  Folder tree under {dataset_root} (up to 3 levels):")
            print_tree(dataset_root, max_depth=3)
        if os.path.isdir("/kaggle/input"):
            print("\n  Datasets available under /kaggle/input (pick the right one):")
            print_tree("/kaggle/input", max_depth=2)
        print("\n  Set the path to the folder that holds the images and labels")
        print("  (or the *_files.txt lists), then re-run.")
        sys.exit(2)
    print(f"  Detected layout: {layout_desc}")
    print()

    # ---- scan labels: counts + which class ids actually appear ----
    per_split = {}
    per_split_class = {}
    class_counts = {}
    all_images = []
    seen_ids = set()
    for key, images in splits.items():
        all_images.extend(images)
        inst = 0
        labels_present = 0
        sc = {}
        for img in images:
            lp = image_to_label(img)
            if os.path.isfile(lp):
                labels_present += 1
            for cid, *_ in read_label(lp):
                inst += 1
                seen_ids.add(cid)
                class_counts[cid] = class_counts.get(cid, 0) + 1
                sc[cid] = sc.get(cid, 0) + 1
        per_split[key] = {
            "image_count": len(images),
            "images_with_labels": labels_present,
            "instance_count": inst,
        }
        per_split_class[key] = sc

    # ---- resolve class names ----
    names, names_source, is_fallback = resolve_names(
        args, dataset_root, yaml_names, yaml_path, seen_ids)
    for cid in seen_ids:          # every id seen in labels must have a label
        names.setdefault(cid, str(cid))
    all_ids = sorted(set(names) | seen_ids)

    print("=" * 70)
    print("CLASSES")
    print("=" * 70)
    print(f"  Source of class names: {names_source}")
    if is_fallback:
        print("  >> WARNING: no class-name list was shipped with the dataset and")
        print("  >> none was supplied, so the names below are just the NUMERIC IDs")
        print("  >> found in the label files. To attach real names, re-run with")
        print("  >> --names \"person,head,...\" or --names-file <file>, using the")
        print("  >> SH17 class list from the dataset README or the SH17 paper.")
    print(f"  Classes to report: {len(all_ids)}  (distinct ids in labels: {len(seen_ids)})")
    print("  Class list (id: name):")
    for cid in all_ids:
        print(f"    {cid:3d}: {names.get(cid, str(cid))}")
    print()

    # Exact class-names string (for pasting to the advisor).
    names_list = [names.get(i, str(i)) for i in all_ids]
    names_csv = ", ".join(names_list)
    print("  Exact class-names string (comma-separated, id order):")
    print(f"    {names_csv}")
    print("  As a list:")
    print(f"    {names_list}")
    names_txt = os.path.join(RESULTS_DIR, "sh17_class_names.txt")
    with open(names_txt, "w", encoding="utf-8") as fh:
        fh.write(f"Source of class names: {names_source}\n")
        if is_fallback:
            fh.write("WARNING: numeric fallback — these are label IDs, not real names.\n")
        fh.write("\nClasses (id: name)\n")
        for cid in all_ids:
            fh.write(f"{cid}: {names.get(cid, str(cid))}\n")
        fh.write("\nComma-separated (id order):\n")
        fh.write(names_csv + "\n")
        fh.write("\nAs a list:\n")
        fh.write(str(names_list) + "\n")
    print(f"  (saved to {names_txt})")
    print()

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
    for cid in all_ids:
        n = class_counts.get(cid, 0)
        pct = (100.0 * n / total_inst) if total_inst else 0.0
        print(f"    {cid:3d}  {names.get(cid, str(cid)):22s}: {n:8d}  ({pct:5.2f}%)")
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
        for cid in all_ids:
            n = class_counts.get(cid, 0)
            pct = (100.0 * n / total_inst) if total_inst else 0.0
            fh.write(f"{cid},{names.get(cid, str(cid))},{n},{pct:.4f}\n")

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
        "dataset_root": dataset_root,
        "yaml_path": yaml_path,
        "layout": layout_desc,
        "class_names_source": names_source,
        "names_are_numeric_fallback": is_fallback,
        "classes": {str(cid): names.get(cid, str(cid)) for cid in all_ids},
        "num_classes": len(all_ids),
        "per_split": per_split,
        "class_counts": {str(cid): class_counts.get(cid, 0) for cid in all_ids},
        "per_split_class_counts": {
            k: {str(cid): v.get(cid, 0) for cid in all_ids} for k, v in per_split_class.items()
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
