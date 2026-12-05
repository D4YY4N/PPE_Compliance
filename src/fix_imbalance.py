"""
fix_imbalance.py  —  Deliverable 1: rebalance the TRAIN split by oversampling.

The rare positive classes (helmet, vest) are swamped by the derived no_ classes.
This script oversamples ONLY the training images that contain at least one
helmet or safety-vest box, repeating each such image `--factor` times (default
4) in a new image list. It writes that list to train_balanced.txt and a
data_balanced.yaml whose train: points at the list, while val: and test: are
copied unchanged — the validation and test sets are NEVER altered, so the
reported metrics stay honest. Before/after box counts are saved to
results/imbalance_fix_counts.csv.

No images are copied or duplicated on disk: the list simply references the same
files more than once, which is how Ultralytics oversamples.

Needs no GPU. Compatible with Python 3.11-3.13.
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

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inspect_sh17 import read_label, image_to_label, default_work_dir  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Class ids in the built 5-class dataset.
O_PERSON, O_HELMET, O_NOHELMET, O_VEST, O_NOVEST = 0, 1, 2, 3, 4
POSITIVE_IDS = (O_HELMET, O_VEST)   # the rare classes we oversample for


def load_names(cfg):
    raw = cfg.get("names", {})
    if isinstance(raw, list):
        return {i: n for i, n in enumerate(raw)}
    return {int(k): v for k, v in raw.items()}


def resolve_root(cfg, data_path):
    """Dataset root for resolving split dirs: the yaml's path: if it exists on
    disk, else the folder the yaml sits in. Lets the same data.yaml work whether
    it's in /kaggle/working or attached read-only under /kaggle/input."""
    p = cfg.get("path")
    if p and os.path.isdir(p):
        return p
    return os.path.dirname(os.path.abspath(data_path))


def list_train_images(cfg, root):
    rel = cfg.get("train")
    if not rel:
        print("ERROR: data.yaml has no train: entry."); sys.exit(2)
    d = rel if os.path.isabs(rel) else os.path.join(root, rel)
    imgs = []
    for ext in IMG_EXTS:
        imgs.extend(glob.glob(os.path.join(d, "**", "*" + ext), recursive=True))
    return sorted(imgs)


def box_counts(image_list, names):
    counts = {cid: 0 for cid in names}
    for img in image_list:
        for cid, *_ in read_label(image_to_label(img)):
            counts[cid] = counts.get(cid, 0) + 1
    return counts


def main():
    ap = argparse.ArgumentParser(description="Oversample helmet/vest images in TRAIN only.")
    ap.add_argument("--work-dir", default=None,
                    help="Writeable base folder (default: /kaggle/working on Kaggle, "
                         "/content on Colab). Used for --data and --out-dir defaults.")
    ap.add_argument("--data", default=None,
                    help="Path to the 5-class data.yaml (default: <work-dir>/ppe5/data.yaml).")
    ap.add_argument("--factor", type=int, default=4,
                    help="How many times to repeat each helmet/vest train image (default 4).")
    ap.add_argument("--out-dir", default=None,
                    help="Where to WRITE train_balanced.txt + data_balanced.yaml "
                         "(default: <work-dir>; must be writeable, the input may be read-only).")
    ap.add_argument("--root", default=None,
                    help="Dataset location (folder with images/ and labels/). When "
                         "given, ANY path inside data.yaml is ignored and this is used.")
    args = ap.parse_args()

    if args.factor < 1:
        print("ERROR: --factor must be >= 1."); sys.exit(2)

    work_dir = args.work_dir or default_work_dir()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    data_path = os.path.abspath(args.data or os.path.join(work_dir, "ppe5", "data.yaml"))
    with open(data_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    names = load_names(cfg)
    # --root wins over anything in data.yaml; otherwise resolve from the yaml.
    if args.root:
        root = os.path.abspath(args.root)
        if not os.path.isdir(root):
            print(f"ERROR: --root not found: {root}"); sys.exit(2)
        train_dir = os.path.join(root, "images", "train")
        train_imgs = []
        for ext in IMG_EXTS:
            train_imgs.extend(glob.glob(os.path.join(train_dir, "**", "*" + ext),
                                        recursive=True))
        train_imgs = sorted(train_imgs)
    else:
        root = resolve_root(cfg, data_path)
        train_imgs = list_train_images(cfg, root)
    if not train_imgs:
        print(f"ERROR: no train images found under {root}/images/train."); sys.exit(2)

    # Split train into positive (has helmet or vest) and the rest.
    positive, rest = [], []
    for img in train_imgs:
        cids = {r[0] for r in read_label(image_to_label(img))}
        (positive if cids & set(POSITIVE_IDS) else rest).append(img)

    # Build the balanced list: every image once, positives repeated --factor times.
    balanced = list(rest) + positive * args.factor

    before = box_counts(train_imgs, names)
    after = box_counts(balanced, names)

    # ---- write train_balanced.txt (absolute paths) to a WRITEABLE folder ----
    # (the dataset root may be a read-only Kaggle input, so never write there.)
    out_dir = os.path.abspath(args.out_dir or work_dir)
    os.makedirs(out_dir, exist_ok=True)
    list_path = os.path.join(out_dir, "train_balanced.txt")
    abs_paths = [os.path.abspath(img) for img in balanced]
    with open(list_path, "w", encoding="utf-8") as fh:
        for p in abs_paths:
            fh.write(p + "\n")

    # Show the first 3 listed paths and confirm they exist (they point at --root).
    print("  first 3 image paths in the list:")
    for p in abs_paths[:3]:
        print(f"    [{'OK ' if os.path.isfile(p) else 'MISSING'}] {p}")
    missing = sum(1 for p in abs_paths if not os.path.isfile(p))
    if missing:
        print(f"  WARNING: {missing} listed image path(s) do not exist!")

    # ---- write data_balanced.yaml (train -> the list; val/test unchanged) ----
    bal_yaml = os.path.join(out_dir, "data_balanced.yaml")
    with open(bal_yaml, "w", encoding="utf-8") as fh:
        fh.write(f"path: {root}\n")
        fh.write(f"train: {list_path}\n")
        fh.write(f"val: {cfg.get('val', 'images/val')}\n")
        fh.write(f"test: {cfg.get('test', 'images/test')}\n")
        fh.write(f"nc: {len(names)}\n")
        fh.write("names:\n")
        for i in sorted(names):
            fh.write(f"  {i}: {names[i]}\n")

    # ---- before/after counts CSV ----
    csv_path = os.path.join(RESULTS_DIR, "imbalance_fix_counts.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["class_id", "class_name", "boxes_before", "boxes_after"])
        for cid in sorted(names):
            wr.writerow([cid, names[cid], before.get(cid, 0), after.get(cid, 0)])

    print("=" * 70)
    print("REBALANCE TRAIN (val/test untouched)")
    print("=" * 70)
    print(f"  train images     : {len(train_imgs)}")
    print(f"  with helmet/vest : {len(positive)}  (repeated x{args.factor})")
    print(f"  without          : {len(rest)}")
    print(f"  balanced list    : {len(balanced)} entries")
    print("\n  boxes per class (before -> after):")
    for cid in sorted(names):
        print(f"    {names[cid]:12s}: {before.get(cid,0):6d} -> {after.get(cid,0):6d}")
    print("\nWrote:")
    print(f"  {list_path}")
    print(f"  {bal_yaml}")
    print(f"  {csv_path}")
    print("\nTrain with:  --data " + bal_yaml)


if __name__ == "__main__":
    main()
