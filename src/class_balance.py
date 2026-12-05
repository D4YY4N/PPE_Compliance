"""
class_balance.py  —  Deliverable 1: measure the class imbalance.

Counts, for every split (train / val / test) of the built 5-class dataset, how
many boxes there are of each class and how many images contain at least one box
of that class. It writes those numbers to results/class_balance.csv, draws a
grouped bar chart (boxes per class per split) to results/class_balance.png, and
prints the imbalance ratio on the train split (most frequent class / least
frequent class) plus the two ratios that matter for PPE: no_helmet:helmet and
no_vest:vest. This is the evidence that the rare positive classes need
rebalancing before training.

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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inspect_sh17 import read_label, image_to_label, default_work_dir  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SPLITS = ("train", "val", "test")


def load_names(cfg):
    raw = cfg.get("names", {})
    if isinstance(raw, list):
        return {i: n for i, n in enumerate(raw)}
    return {int(k): v for k, v in raw.items()}


def resolve_root(cfg, data_path):
    """Dataset root for resolving split dirs. Uses the yaml's path: if it exists
    on disk, else the folder the yaml sits in. This lets the same data.yaml work
    whether it's in /kaggle/working or attached read-only under /kaggle/input."""
    p = cfg.get("path")
    if p and os.path.isdir(p):
        return p
    return os.path.dirname(os.path.abspath(data_path))


def split_image_dir(cfg, root, split):
    rel = cfg.get(split)
    if not rel:
        return None
    return rel if os.path.isabs(rel) else os.path.join(root, rel)


def count_split(img_dir, names):
    """Return (boxes_per_class, images_per_class, n_images)."""
    boxes = {cid: 0 for cid in names}
    imgs_with = {cid: 0 for cid in names}
    if not img_dir or not os.path.isdir(img_dir):
        return boxes, imgs_with, 0
    images = []
    for ext in IMG_EXTS:
        images.extend(glob.glob(os.path.join(img_dir, "**", "*" + ext), recursive=True))
    for img in images:
        present = set()
        for cid, *_ in read_label(image_to_label(img)):
            boxes[cid] = boxes.get(cid, 0) + 1
            present.add(cid)
        for cid in present:
            imgs_with[cid] = imgs_with.get(cid, 0) + 1
    return boxes, imgs_with, len(images)


def main():
    ap = argparse.ArgumentParser(description="Report class balance of the 5-class dataset.")
    ap.add_argument("--work-dir", default=None,
                    help="Writeable base folder (default: /kaggle/working on Kaggle, "
                         "/content on Colab). Used for --data if --data is not given.")
    ap.add_argument("--data", default=None,
                    help="Path to the 5-class data.yaml (default: <work-dir>/ppe5/data.yaml).")
    args = ap.parse_args()

    data = args.data or os.path.join(args.work_dir or default_work_dir(), "ppe5", "data.yaml")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(data, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    names = load_names(cfg)
    root = resolve_root(cfg, data)

    per_split = {}
    for split in SPLITS:
        img_dir = split_image_dir(cfg, root, split)
        boxes, imgs_with, n_imgs = count_split(img_dir, names)
        per_split[split] = {"boxes": boxes, "images": imgs_with, "n_images": n_imgs}
        print(f"  {split:5s}: {n_imgs} images")
        for cid in sorted(names):
            print(f"      {cid} {names[cid]:12s}  boxes={boxes.get(cid,0):6d}  "
                  f"images={imgs_with.get(cid,0):6d}")

    # ---- CSV ----
    csv_path = os.path.join(RESULTS_DIR, "class_balance.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["split", "class_id", "class_name", "boxes", "images"])
        for split in SPLITS:
            for cid in sorted(names):
                wr.writerow([split, cid, names[cid],
                             per_split[split]["boxes"].get(cid, 0),
                             per_split[split]["images"].get(cid, 0)])

    # ---- Bar chart: boxes per class, grouped by split ----
    png_path = os.path.join(RESULTS_DIR, "class_balance.png")
    class_ids = sorted(names)
    labels = [names[c] for c in class_ids]
    x = range(len(class_ids))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, split in enumerate(SPLITS):
        vals = [per_split[split]["boxes"].get(c, 0) for c in class_ids]
        ax.bar([xi + (i - 1) * width for xi in x], vals, width, label=split)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=20)
    ax.set_ylabel("boxes")
    ax.set_title("Class balance — boxes per class by split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)

    # ---- Imbalance ratios (on train) ----
    tb = per_split["train"]["boxes"]
    nonzero = [v for v in tb.values() if v > 0]
    print("\n" + "=" * 70)
    print("IMBALANCE (train split)")
    print("=" * 70)
    if nonzero:
        ratio = max(nonzero) / min(nonzero)
        hi = max(tb, key=lambda c: tb[c]); lo = min((c for c in tb if tb[c] > 0),
                                                     key=lambda c: tb[c])
        print(f"  overall max/min box ratio : {ratio:.1f} : 1  "
              f"({names[hi]} {tb[hi]} vs {names[lo]} {tb[lo]})")

    def ratio_of(a_name, b_name):
        inv = {v: k for k, v in names.items()}
        a, b = inv.get(a_name), inv.get(b_name)
        if a is None or b is None or tb.get(b, 0) == 0:
            return None
        return tb.get(a, 0) / tb[b]

    for neg, pos in (("no_helmet", "helmet"), ("no_vest", "vest")):
        r = ratio_of(neg, pos)
        if r is not None:
            print(f"  {neg}:{pos} ratio".ljust(28) + f": {r:.1f} : 1")

    print("\nWrote:")
    print(f"  {csv_path}")
    print(f"  {png_path}")


if __name__ == "__main__":
    main()
