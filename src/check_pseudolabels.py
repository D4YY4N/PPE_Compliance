"""
check_pseudolabels.py  —  verify the DERIVED no_helmet / no_vest boxes.

build_dataset.py invents no_helmet (from bare heads) and no_vest (from the
torsos of un-vested people). Those are pseudo-labels, so they must be eyeballed.

Two modes (--focus):
  derived    (default) sample images that contain a no_helmet box and images
             that contain a no_vest box, so you can confirm the invented boxes
             land on bare heads / un-vested torsos.
  compliant  sample images whose ORIGINAL SH17 labels have at least one helmet
             or safety-vest (i.e. someone IS wearing gear), and draw every
             derived no_helmet / no_vest box on them. This exposes the opposite
             failure: a no_ box wrongly stamped on a person who is compliant.
             A no_ box is counted "wrong" when it sits on top of a real
             helmet/vest box (overlap over its own area >= the threshold).

Outputs:
  results/pseudolabel_check/           annotated images (derived mode)
  results/pseudolabel_check.csv        one row per image, a 'verdict' column to fill
  results/pseudolabel_check_compliant/ annotated images (compliant mode)
  results/pseudolabel_check_compliant.csv  verdict + wrong-box count per image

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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inspect_sh17 import default_work_dir  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CHECK_DIR = os.path.join(RESULTS_DIR, "pseudolabel_check")
CHECK_DIR_COMPLIANT = os.path.join(RESULTS_DIR, "pseudolabel_check_compliant")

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
O_PERSON, O_HELMET, O_NOHELMET, O_VEST, O_NOVEST = 0, 1, 2, 3, 4
IMG_EXTS = (".jpg", ".jpeg", ".png")

# A derived no_ box is flagged "wrong" when this much of its own area overlaps a
# real positive box of the matching type (no_helmet vs helmet, no_vest vs vest).
WRONG_OVERLAP_THR = 0.30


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


def _corners(box):
    """(cx, cy, w, h) normalized -> (x1, y1, x2, y2)."""
    _, cx, cy, w, h = box
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def overlap_over_first(a, b):
    """Fraction of box a's area that lies inside box b (0..1)."""
    ax1, ay1, ax2, ay2 = _corners(a)
    bx1, by1, bx2, by2 = _corners(b)
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    area_a = max(1e-9, (ax2 - ax1) * (ay2 - ay1))
    return inter / area_a


def count_wrong_no_boxes(rows):
    """How many derived no_ boxes sit on top of a real positive of their type."""
    helmets = [r for r in rows if r[0] == O_HELMET]
    vests = [r for r in rows if r[0] == O_VEST]
    wrong = 0
    for r in rows:
        if r[0] == O_NOHELMET:
            if any(overlap_over_first(r, h) >= WRONG_OVERLAP_THR for h in helmets):
                wrong += 1
        elif r[0] == O_NOVEST:
            if any(overlap_over_first(r, v) >= WRONG_OVERLAP_THR for v in vests):
                wrong += 1
    return wrong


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


def run_derived(images, cache, n):
    """Default mode: sample images that HAVE a no_helmet / no_vest box."""
    os.makedirs(CHECK_DIR, exist_ok=True)
    with_nohelmet = [img for img in images if O_NOHELMET in {r[0] for r in cache[img]}]
    with_novest = [img for img in images if O_NOVEST in {r[0] for r in cache[img]}]

    pick_nh = random.sample(with_nohelmet, min(n, len(with_nohelmet)))
    pick_nv = random.sample(with_novest, min(n, len(with_novest)))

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


def run_compliant(images, cache, n):
    """Compliant mode: sample images that HAVE a real helmet/vest, and show
    every derived no_ box drawn on them, to catch no_ boxes wrongly placed on
    people who are actually wearing gear."""
    os.makedirs(CHECK_DIR_COMPLIANT, exist_ok=True)
    compliant = [img for img in images
                 if {O_HELMET, O_VEST} & {r[0] for r in cache[img]}]

    picks = random.sample(compliant, min(n, len(compliant)))
    print(f"  images with a real helmet/vest: {len(compliant)} (sampling {len(picks)})")

    rows_csv = []
    total_wrong = 0
    for img in picks:
        base = os.path.splitext(os.path.basename(img))[0]
        rows = cache[img]
        out_name = f"compliant__{base}.jpg"
        if not draw(img, rows, os.path.join(CHECK_DIR_COMPLIANT, out_name)):
            continue
        wrong = count_wrong_no_boxes(rows)
        total_wrong += wrong
        rows_csv.append({
            "image": out_name,
            "num_helmet": sum(1 for r in rows if r[0] == O_HELMET),
            "num_vest": sum(1 for r in rows if r[0] == O_VEST),
            "num_no_helmet": sum(1 for r in rows if r[0] == O_NOHELMET),
            "num_no_vest": sum(1 for r in rows if r[0] == O_NOVEST),
            "wrong_no_boxes_auto": wrong,   # no_ boxes sitting on a real helmet/vest
            "verdict_correct_or_wrong": "",  # <-- you fill this in
            "notes": "",
        })

    csv_path = os.path.join(RESULTS_DIR, "pseudolabel_check_compliant.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=[
            "image", "num_helmet", "num_vest", "num_no_helmet", "num_no_vest",
            "wrong_no_boxes_auto", "verdict_correct_or_wrong", "notes"])
        wr.writeheader()
        wr.writerows(rows_csv)

    flagged = sum(1 for r in rows_csv if r["wrong_no_boxes_auto"] > 0)
    print(f"  Wrote {len(rows_csv)} annotated images to: {CHECK_DIR_COMPLIANT}")
    print(f"  Auto-flagged {total_wrong} wrong no_ box(es) across "
          f"{flagged} image(s) (overlap >= {WRONG_OVERLAP_THR:g} with a real helmet/vest).")
    print(f"  Fill in verdicts here: {csv_path}")


def main():
    ap = argparse.ArgumentParser(description="Check derived no_helmet/no_vest pseudo-labels.")
    ap.add_argument("--work-dir", default=None,
                    help="Writeable base folder (default: /kaggle/working on Kaggle, "
                         "/content on Colab). Used for --out if --out is not given.")
    ap.add_argument("--out", default=None,
                    help="Built dataset folder (default: <work-dir>/ppe5).")
    ap.add_argument("--n", type=int, default=50,
                    help="How many images to sample (default 50).")
    ap.add_argument("--focus", choices=["derived", "compliant"], default="derived",
                    help="'derived' = images with a no_ box (default); "
                         "'compliant' = images with a real helmet/vest, to catch "
                         "no_ boxes wrongly placed on people wearing gear.")
    args = ap.parse_args()

    out = args.out or os.path.join(args.work_dir or default_work_dir(), "ppe5")
    images = collect_images(os.path.abspath(out))
    if not images:
        print(f"No images found under {out}/images/. Run build_dataset.py first.")
        sys.exit(2)

    cache = {img: read_label(label_for_image(img)) for img in images}

    if args.focus == "compliant":
        run_compliant(images, cache, args.n)
    else:
        run_derived(images, cache, args.n)


if __name__ == "__main__":
    main()
