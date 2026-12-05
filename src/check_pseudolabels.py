"""
check_pseudolabels.py  —  verify the DERIVED no_helmet / no_vest boxes.

build_dataset.py invents no_helmet (from bare heads) and no_vest (from the
torsos of un-vested people). Those are pseudo-labels, so they must be eyeballed.
This script samples images from the built 5-class dataset that contain a
no_helmet box and images that contain a no_vest box, draws all 5-class boxes
onto them (so you see the context), and writes a CSV where you mark each
sampled image correct or wrong.

Outputs:
  results/pseudolabel_check/      annotated images
  results/pseudolabel_check.csv   one row per image, a 'verdict' column to fill

Compatible with Python 3.11-3.13.
"""

import os
import sys
import csv
import glob
import random
import argparse

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import cv2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CHECK_DIR = os.path.join(RESULTS_DIR, "pseudolabel_check")

SEED = 42
random.seed(SEED)

NAMES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
COLORS = {                      # BGR
    0: (0, 180, 0),             # person  green
    1: (0, 220, 0),             # helmet  bright green
    2: (0, 0, 230),             # no_helmet red
    3: (220, 160, 0),           # vest    blue-ish
    4: (0, 140, 255),           # no_vest orange
}
O_NOHELMET, O_NOVEST = 2, 4
IMG_EXTS = (".jpg", ".jpeg", ".png")


def read_label(path):
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 5:
                rows.append((int(float(p[0])), *(float(x) for x in p[1:5])))
    return rows


def label_for_image(img_path):
    p = img_path.replace("\\", "/")
    if "/images/" in p:
        p = p.replace("/images/", "/labels/", 1)
    return os.path.splitext(p)[0] + ".txt"


def draw(img_path, rows, out_path):
    img = cv2.imread(img_path)
    if img is None:
        return False
    H, W = img.shape[:2]
    for cid, cx, cy, w, h in rows:
        x1 = int((cx - w / 2) * W); y1 = int((cy - h / 2) * H)
        x2 = int((cx + w / 2) * W); y2 = int((cy + h / 2) * H)
        col = COLORS.get(cid, (200, 200, 200))
        thick = 3 if cid in (O_NOHELMET, O_NOVEST) else 1
        cv2.rectangle(img, (x1, y1), (x2, y2), col, thick)
        label = NAMES[cid] if cid < len(NAMES) else str(cid)
        cv2.putText(img, label, (x1 + 2, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    cv2.imwrite(out_path, img)
    return True


def collect_images(out_dir):
    imgs = []
    for split in ("train", "val", "test"):
        d = os.path.join(out_dir, "images", split)
        for ext in IMG_EXTS:
            imgs.extend(glob.glob(os.path.join(d, "*" + ext)))
    return sorted(imgs)


def main():
    ap = argparse.ArgumentParser(description="Check derived no_helmet/no_vest pseudo-labels.")
    ap.add_argument("--out", default="/kaggle/working/ppe5",
                    help="Built dataset folder (from build_dataset.py).")
    ap.add_argument("--n", type=int, default=50,
                    help="How many images to sample per derived class (default 50).")
    args = ap.parse_args()

    os.makedirs(CHECK_DIR, exist_ok=True)
    images = collect_images(os.path.abspath(args.out))
    if not images:
        print(f"No images found under {args.out}/images/. Run build_dataset.py first.")
        sys.exit(2)

    # bucket images by which derived class they contain
    with_nohelmet, with_novest = [], []
    cache = {}
    for img in images:
        rows = read_label(label_for_image(img))
        cache[img] = rows
        cids = {r[0] for r in rows}
        if O_NOHELMET in cids:
            with_nohelmet.append(img)
        if O_NOVEST in cids:
            with_novest.append(img)

    pick_nh = random.sample(with_nohelmet, min(args.n, len(with_nohelmet)))
    pick_nv = random.sample(with_novest, min(args.n, len(with_novest)))

    print(f"  images with no_helmet: {len(with_nohelmet)} (sampling {len(pick_nh)})")
    print(f"  images with no_vest  : {len(with_novest)} (sampling {len(pick_nv)})")

    rows_csv = []
    seen = set()
    for focus, picks in (("no_helmet", pick_nh), ("no_vest", pick_nv)):
        for img in picks:
            base = os.path.splitext(os.path.basename(img))[0]
            key = (focus, base)
            if key in seen:
                continue
            seen.add(key)
            out_name = f"{focus}__{base}.jpg"
            if draw(img, cache[img], os.path.join(CHECK_DIR, out_name)):
                rows_csv.append({
                    "focus_class": focus,
                    "image": out_name,
                    "num_no_helmet": sum(1 for r in cache[img] if r[0] == O_NOHELMET),
                    "num_no_vest": sum(1 for r in cache[img] if r[0] == O_NOVEST),
                    "verdict_correct_or_wrong": "",   # <-- you fill this in
                    "notes": "",
                })

    csv_path = os.path.join(RESULTS_DIR, "pseudolabel_check.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=[
            "focus_class", "image", "num_no_helmet", "num_no_vest",
            "verdict_correct_or_wrong", "notes"])
        wr.writeheader()
        wr.writerows(rows_csv)

    print(f"  Wrote {len(rows_csv)} annotated images to: {CHECK_DIR}")
    print(f"  Fill in verdicts here: {csv_path}")


if __name__ == "__main__":
    main()
