"""
build_dataset.py  —  Deliverable 1, Task 1: build the 5-class PPE dataset.

Converts SH17 (17 classes, no negatives) into your project's 5 classes:
    0 person, 1 helmet, 2 no_helmet, 3 vest, 4 no_vest

Derivation rules (pure geometry on the normalized SH17 boxes):
  * person / helmet / safety-vest  ->  person / helmet / vest  (direct).
  * no_helmet: a 'head' box with NO 'helmet' overlapping it, measured by
    containment = intersection / head-box area (threshold, default 0.3).
    A head covered by a helmet is dropped (the helmet box already covers it).
  * no_vest: a 'person' box with NO 'safety-vest' inside it, measured by
    containment of the vest box inside the person (threshold). The emitted
    no_vest box covers the person's UPPER TORSO, not the whole body, and is
    only created for persons tall enough for a vest to be visible
    (min-person-height, as a fraction of image height).
  * All other SH17 classes are dropped.

Your own labelled local frames (optional --local-frames) become the TEST split
and keep their real labels unchanged — the rules never touch them.

Output: a self-contained YOLO dataset (images + new labels copied into --out),
so training never sees SH17's original 17-class labels.

Compatible with Python 3.11-3.13.
"""

import os
import sys
import csv
import glob
import time
import argparse
import multiprocessing as mp

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inspect_sh17 import (_resolve_listed_image, read_label, image_to_label,  # noqa: E402
                          default_work_dir)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# SH17 source class ids we care about
SRC_PERSON, SRC_HELMET, SRC_HEAD, SRC_VEST = 0, 10, 12, 16

# Output (5-class) ids and order
OUT_NAMES = ["person", "helmet", "no_helmet", "vest", "no_vest"]
O_PERSON, O_HELMET, O_NOHELMET, O_VEST, O_NOVEST = 0, 1, 2, 3, 4

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
MAX_SIDE = 1280
JPEG_QUALITY = 90


# --------------------------------------------------------------------------- #
# Geometry (all boxes are normalized xywh: cx, cy, w, h in 0..1)
# --------------------------------------------------------------------------- #
def _xyxy(b):
    cx, cy, w, h = b
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def _area_xyxy(x1, y1, x2, y2):
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def containment(a, b):
    """Fraction of box a that lies inside box b (intersection / area(a))."""
    ax1, ay1, ax2, ay2 = _xyxy(a)
    bx1, by1, bx2, by2 = _xyxy(b)
    inter = _area_xyxy(max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2))
    area_a = _area_xyxy(ax1, ay1, ax2, ay2)
    return inter / area_a if area_a > 0 else 0.0


def synth_torso(person, torso_top=0.20, torso_bottom=0.55, torso_inset=0.20):
    """Upper-torso sub-box of a person box (normalized xywh in, xywh out)."""
    x1, y1, x2, y2 = _xyxy(person)
    w = x2 - x1
    h = y2 - y1
    tx1 = x1 + torso_inset * w
    tx2 = x2 - torso_inset * w
    ty1 = y1 + torso_top * h
    ty2 = y1 + torso_bottom * h
    cx = (tx1 + tx2) / 2
    cy = (ty1 + ty2) / 2
    tw = max(0.0, tx2 - tx1)
    th = max(0.0, ty2 - ty1)
    # clamp into [0,1]
    cx = min(1.0, max(0.0, cx))
    cy = min(1.0, max(0.0, cy))
    return (cx, cy, tw, th)


def derive_boxes(rows, helmet_head_thr=0.3, vest_person_thr=0.5,
                 min_person_height=0.12, torso_top=0.20, torso_bottom=0.55,
                 torso_inset=0.20):
    """Map SH17 label rows to 5-class boxes.

    rows: list of (class_id, cx, cy, w, h) normalized (from a SH17 label file).
    Returns (out_rows, counts):
      out_rows: list of (out_class_id, cx, cy, w, h)
      counts:   dict of per-rule tallies
    """
    persons = [(cx, cy, w, h) for (c, cx, cy, w, h) in rows if c == SRC_PERSON]
    helmets = [(cx, cy, w, h) for (c, cx, cy, w, h) in rows if c == SRC_HELMET]
    heads = [(cx, cy, w, h) for (c, cx, cy, w, h) in rows if c == SRC_HEAD]
    vests = [(cx, cy, w, h) for (c, cx, cy, w, h) in rows if c == SRC_VEST]

    out = []
    counts = {k: 0 for k in
              ("person", "helmet", "vest", "no_helmet", "no_vest",
               "head_with_helmet_dropped", "person_with_vest",
               "person_too_small_skipped")}

    for p in persons:
        out.append((O_PERSON,) + p)
        counts["person"] += 1
    for hb in helmets:
        out.append((O_HELMET,) + hb)
        counts["helmet"] += 1
    for vb in vests:
        out.append((O_VEST,) + vb)
        counts["vest"] += 1

    # no_helmet: head not covered by a helmet
    for head in heads:
        cover = max((containment(head, hl) for hl in helmets), default=0.0)
        if cover < helmet_head_thr:
            out.append((O_NOHELMET,) + head)
            counts["no_helmet"] += 1
        else:
            counts["head_with_helmet_dropped"] += 1

    # no_vest: person (tall enough) with no vest inside it
    for person in persons:
        if person[3] < min_person_height:            # person[3] = normalized height
            counts["person_too_small_skipped"] += 1
            continue
        has_vest = any(containment(v, person) >= vest_person_thr for v in vests)
        if has_vest:
            counts["person_with_vest"] += 1
        else:
            out.append((O_NOVEST,) + synth_torso(person, torso_top,
                                                 torso_bottom, torso_inset))
            counts["no_vest"] += 1

    return out, counts


# --------------------------------------------------------------------------- #
# I/O helpers
# --------------------------------------------------------------------------- #
def find_list_file(root, name):
    """Find train_files.txt / val_files.txt in root or one level below."""
    for pat in (name, os.path.join("*", name)):
        hits = sorted(glob.glob(os.path.join(root, pat)))
        if hits:
            return hits[0]
    return None


def resize_and_save(src_img_path, dst_jpg_path):
    """Resize so the longest side <= MAX_SIDE (never upscale), save JPEG q90.

    Uses PIL. For JPEG sources it calls Image.draft() BEFORE loading, so the
    decoder shrinks the image while reading (reads at a reduced DCT scale that
    is still >= the target) instead of fully decoding a huge image and then
    downsampling — a large speed-up on big photos. draft() is a no-op for
    non-JPEG formats. The final size still follows the exact same policy as
    before (longest side <= MAX_SIDE, never upscale). Returns True on success.
    """
    im = None
    try:
        im = Image.open(src_img_path)
        w, h = im.size
        scale = min(1.0, float(MAX_SIDE) / max(w, h))
        target = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        # Hint the (JPEG) decoder to read at a reduced scale near the target.
        im.draft(None, target)
        im = im.convert("RGB")
        if im.size != target:
            im = im.resize(target, Image.LANCZOS)
        im.save(dst_jpg_path, "JPEG", quality=JPEG_QUALITY)
        return True
    except Exception:
        return False
    finally:
        if im is not None:
            try:
                im.close()
            except Exception:
                pass


def _resize_worker(task):
    """Pool worker: task = (src, dst). Returns (dst, ok)."""
    src, dst = task
    return dst, resize_and_save(src, dst)


def write_label(path, out_rows):
    with open(path, "w", encoding="utf-8") as fh:
        for cid, cx, cy, w, h in out_rows:
            cx = min(1.0, max(0.0, cx)); cy = min(1.0, max(0.0, cy))
            w = min(1.0, max(0.0, w)); h = min(1.0, max(0.0, h))
            if w <= 0 or h <= 0:
                continue
            fh.write(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def unique_basename(name, used):
    """Avoid name collisions across source folders."""
    base = os.path.splitext(os.path.basename(name))[0]
    cand = base
    i = 1
    while cand in used:
        cand = f"{base}_{i}"
        i += 1
    used.add(cand)
    return cand


# --------------------------------------------------------------------------- #
# Split processing
# --------------------------------------------------------------------------- #
def process_sh17_split(split, image_paths, out_dir, params, counts, basenames,
                       limit=None, workers=1):
    """Derive + copy one SH17 split (train/val). Returns images written.

    Two phases, so the slow image copy/resize runs in parallel across CPU cores:
      1. (sequential, cheap) read each label, derive the 5-class boxes, tally
         counts, and assign a unique output basename.
      2. (parallel) resize + save every image; labels are written only for the
         images that saved successfully, so the output content is unchanged.
    """
    img_out = os.path.join(out_dir, "images", split)
    lbl_out = os.path.join(out_dir, "labels", split)
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    if limit is not None:
        image_paths = image_paths[:limit]

    t0 = time.time()

    # Phase 1 — derive labels + plan output names (fast, order-preserving).
    plan = []   # (src_img, dst_img, dst_lbl, out_rows)
    for img_path in image_paths:
        rows = read_label(image_to_label(img_path))
        out_rows, c = derive_boxes(rows, **params)
        for k, v in c.items():
            counts[k] = counts.get(k, 0) + v
        name = unique_basename(img_path, basenames[split])
        plan.append((img_path,
                     os.path.join(img_out, name + ".jpg"),
                     os.path.join(lbl_out, name + ".txt"),
                     out_rows))

    # Phase 2 — resize + save images in parallel.
    copy_tasks = [(p[0], p[1]) for p in plan]
    total = len(copy_tasks)
    ok = {}
    workers = max(1, int(workers))
    if workers == 1 or total < 2:
        for j, task in enumerate(copy_tasks, 1):
            dst, good = _resize_worker(task)
            ok[dst] = good
            if j % 500 == 0:
                print(f"    [{split}] {j}/{total} images "
                      f"({time.time() - t0:.1f}s elapsed)")
    else:
        with mp.Pool(processes=workers) as pool:
            for j, (dst, good) in enumerate(
                    pool.imap(_resize_worker, copy_tasks, chunksize=8), 1):
                ok[dst] = good
                if j % 500 == 0:
                    print(f"    [{split}] {j}/{total} images "
                          f"({time.time() - t0:.1f}s elapsed)")

    # Write labels only for images that were saved (unchanged behaviour).
    written = 0
    for _src, dst_img, dst_lbl, out_rows in plan:
        if ok.get(dst_img):
            write_label(dst_lbl, out_rows)
            written += 1
    print(f"  {split}: wrote {written} images in {time.time() - t0:.1f}s "
          f"(workers={workers})")
    return written


def process_local_split(local_dir, out_dir, basenames, limit=None):
    """Copy local labelled frames into the TEST split, labels UNCHANGED."""
    img_out = os.path.join(out_dir, "images", "test")
    lbl_out = os.path.join(out_dir, "labels", "test")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    images = []
    for ext in IMG_EXTS:
        images.extend(glob.glob(os.path.join(local_dir, "**", "*" + ext),
                                recursive=True))
    images = sorted(images)
    written = 0
    for img_path in images:
        if limit is not None and written >= limit:
            break
        src_lbl = image_to_label(img_path)
        name = unique_basename(img_path, basenames["test"])
        if not resize_and_save(img_path, os.path.join(img_out, name + ".jpg")):
            continue
        # copy label verbatim (real labels, never altered); empty if none
        dst_lbl = os.path.join(lbl_out, name + ".txt")
        if os.path.isfile(src_lbl):
            with open(src_lbl, "r", encoding="utf-8") as fh:
                content = fh.read()
            with open(dst_lbl, "w", encoding="utf-8") as fh:
                fh.write(content)
        else:
            open(dst_lbl, "w").close()
        written += 1
    print(f"  test (local frames): wrote {written} images")
    return written


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Build the 5-class PPE dataset from SH17.")
    ap.add_argument("sh17", help="SH17 dataset root (folder with images/labels + *_files.txt).")
    ap.add_argument("--work-dir", default=None,
                    help="Writeable base folder (default: /kaggle/working on Kaggle, "
                         "/content on Colab). Used for --out if --out is not given.")
    ap.add_argument("--out", default=None, help="Output dataset folder (default: <work-dir>/ppe5).")
    ap.add_argument("--local-frames", default=None,
                    help="Folder of your labelled local frames -> TEST split (optional).")
    ap.add_argument("--helmet-head-threshold", type=float, default=0.3)
    ap.add_argument("--vest-person-threshold", type=float, default=0.5)
    ap.add_argument("--min-person-height", type=float, default=0.12,
                    help="Min person-box height (fraction of image height) for no_vest.")
    ap.add_argument("--limit", type=int, default=None, help="Process at most N images per split (quick test).")
    ap.add_argument("--workers", type=int, default=0,
                    help="Parallel processes for image resize (0 = all CPU cores).")
    args = ap.parse_args()

    workers = args.workers if args.workers and args.workers > 0 else (os.cpu_count() or 1)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    work_dir = os.path.abspath(args.work_dir or default_work_dir())
    out_dir = os.path.abspath(args.out or os.path.join(work_dir, "ppe5"))
    os.makedirs(out_dir, exist_ok=True)

    params = dict(helmet_head_thr=args.helmet_head_threshold,
                  vest_person_thr=args.vest_person_threshold,
                  min_person_height=args.min_person_height)

    # locate SH17 split lists
    sh17 = os.path.abspath(args.sh17)
    train_txt = find_list_file(sh17, "train_files.txt")
    val_txt = find_list_file(sh17, "val_files.txt")
    if not train_txt or not val_txt:
        print("ERROR: could not find train_files.txt / val_files.txt under:")
        print(f"  {sh17}")
        sys.exit(2)

    def load_list(txt):
        base = os.path.dirname(txt)
        with open(txt, "r", encoding="utf-8") as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
        return [_resolve_listed_image(ln, base) for ln in lines]

    train_imgs = load_list(train_txt)
    val_imgs = load_list(val_txt)

    print("=" * 70)
    print("BUILD 5-CLASS PPE DATASET")
    print("=" * 70)
    print(f"  SH17 root : {sh17}")
    print(f"  Output    : {out_dir}")
    print(f"  Thresholds: helmet/head={args.helmet_head_threshold}, "
          f"vest/person={args.vest_person_threshold}, "
          f"min_person_height={args.min_person_height}")
    print(f"  Limit     : {args.limit if args.limit else 'none (full run)'}")
    print(f"  Workers   : {workers} (CPU cores for resize)")
    print(f"  train list: {len(train_imgs)} images")
    print(f"  val list  : {len(val_imgs)} images")
    print()

    counts = {}
    basenames = {"train": set(), "val": set(), "test": set()}
    t_all = time.time()

    n_train = process_sh17_split("train", train_imgs, out_dir, params, counts,
                                 basenames, limit=args.limit, workers=workers)
    n_val = process_sh17_split("val", val_imgs, out_dir, params, counts,
                               basenames, limit=args.limit, workers=workers)
    n_test = 0
    if args.local_frames:
        n_test = process_local_split(args.local_frames, out_dir, basenames,
                                     limit=args.limit)
    else:
        os.makedirs(os.path.join(out_dir, "images", "test"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", "test"), exist_ok=True)
        print("  test: no --local-frames given (test split left empty for now)")

    # ---- derived label counts CSV ----
    counts_csv = os.path.join(RESULTS_DIR, "derived_label_counts.csv")
    rule_of = {
        "person": "direct_from_person",
        "helmet": "direct_from_helmet",
        "vest": "direct_from_safety_vest",
        "no_helmet": "head_without_helmet",
        "no_vest": "person_without_vest",
        "head_with_helmet_dropped": "dropped_head_covered_by_helmet",
        "person_with_vest": "person_already_vested",
        "person_too_small_skipped": "skipped_tiny_person_no_vest",
    }
    with open(counts_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "rule", "count"])
        for k in ("person", "helmet", "no_helmet", "vest", "no_vest",
                  "head_with_helmet_dropped", "person_with_vest",
                  "person_too_small_skipped"):
            w.writerow([k, rule_of[k], counts.get(k, 0)])

    print()
    print("=" * 70)
    print("DERIVED BOX COUNTS (5-class)")
    print("=" * 70)
    for k in ("person", "helmet", "no_helmet", "vest", "no_vest"):
        print(f"    {k:10s}: {counts.get(k, 0)}")
    print("  (info)")
    for k in ("head_with_helmet_dropped", "person_with_vest", "person_too_small_skipped"):
        print(f"    {k:28s}: {counts.get(k, 0)}")
    print(f"  Saved: {counts_csv}")
    print()

    # ---- leakage check ----
    inter_tv = basenames["train"] & basenames["val"]
    inter_tt = basenames["train"] & basenames["test"]
    inter_vt = basenames["val"] & basenames["test"]
    print("=" * 70)
    print("FILENAME LEAKAGE CHECK ACROSS SPLITS")
    print("=" * 70)
    print(f"  train∩val : {len(inter_tv)} shared filenames")
    print(f"  train∩test: {len(inter_tt)} shared filenames")
    print(f"  val∩test  : {len(inter_vt)} shared filenames")
    if inter_tv or inter_tt or inter_vt:
        print("  WARNING: overlapping filenames across splits!")
    else:
        print("  OK: no filename appears in more than one split.")
    print()

    # ---- data.yaml (self-contained; never points at SH17) ----
    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as fh:
        fh.write(f"path: {out_dir}\n")
        fh.write("train: images/train\n")
        fh.write("val: images/val\n")
        fh.write("test: images/test\n")
        fh.write(f"nc: {len(OUT_NAMES)}\n")
        fh.write("names:\n")
        for i, nm in enumerate(OUT_NAMES):
            fh.write(f"  {i}: {nm}\n")

    print("=" * 70)
    print("DONE")
    print("=" * 70)
    print(f"  images: train={n_train}, val={n_val}, test={n_test}")
    print(f"  data.yaml: {yaml_path}")
    print(f"  total elapsed: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
