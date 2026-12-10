"""
finalize_dataset.py  —  Deliverable 1, Stage 3: assemble the FINAL 5-class dataset.

Works FROM an already-built ppe5 folder (no raw SH17 needed). It does four things:

  1. Carves a random `--sh17-test-frac` (default 10%) of the ppe5 TRAIN images
     (seeded, default seed 42) into a held-out `sh17_test` split that is NEVER
     used for training or validation. The remaining 90% stays as `train`.
  2. Adds your manually corrected local TRAIN frames (images + labels, all five
     classes) into `train`, because they are now human-verified.
  3. Puts your manually corrected local TEST frames into a separate `local_test`
     split (your real-site deployment domain).
  4. Writes a self-contained data.yaml with train / val / sh17_test / local_test,
     prints a leakage check across every split and the box count per class per
     split, and (unless --no-zip) writes ppe5_final.zip.

Local frames named in data/local/exclude_frames.txt are left out of both `train`
and `local_test` (frames that show a worker but have no labels yet).

Images are copied byte-for-byte (already resized upstream); labels are copied
unchanged. No model, no GPU, no SH17. Compatible with Python 3.11-3.13.
"""

import os
import sys
import glob
import random
import shutil
import hashlib
import zipfile
import argparse

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inspect_sh17 import default_work_dir  # noqa: E402

CLASS_ORDER = ["person", "helmet", "no_helmet", "vest", "no_vest"]
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SPLITS = ["train", "val", "sh17_test", "local_test"]
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXCLUDE_FILE = os.path.join(PROJECT_ROOT, "data", "local", "exclude_frames.txt")


# --------------------------------------------------------------------------- #
def stem_of(path):
    return os.path.splitext(os.path.basename(path))[0]


def list_images(folder):
    """All image paths under a folder (recursive), sorted."""
    out = []
    for ext in IMG_EXTS:
        out.extend(glob.glob(os.path.join(folder, "**", "*" + ext), recursive=True))
        out.extend(glob.glob(os.path.join(folder, "**", "*" + ext.upper()), recursive=True))
    return sorted(set(out))


def label_for(img_path, labels_root=None):
    """The .txt that pairs with an image: alongside it, or mirrored under
    labels_root (ppe5 layout images/<split> <-> labels/<split>)."""
    stem = stem_of(img_path)
    cand = os.path.splitext(img_path)[0] + ".txt"
    if os.path.isfile(cand):
        return cand
    if labels_root:
        # mirror .../images/<split>/x.jpg -> .../labels/<split>/x.txt
        parts = img_path.replace("\\", "/").split("/")
        if "images" in parts:
            mirrored = img_path.replace("/images/", "/labels/").replace("\\images\\", "\\labels\\")
            mirrored = os.path.splitext(mirrored)[0] + ".txt"
            if os.path.isfile(mirrored):
                return mirrored
        g = glob.glob(os.path.join(labels_root, "**", stem + ".txt"), recursive=True)
        if g:
            return g[0]
    return None


def read_exclude(path):
    """Frame names to skip: one per line, '#' starts a comment."""
    with open(path, encoding="utf-8") as fh:
        names = [ln.split("#")[0].strip() for ln in fh]
    return {stem_of(n) if n.lower().endswith(IMG_EXTS) else n for n in names if n}


def read_rows(label_path):
    rows = []
    if label_path and os.path.isfile(label_path):
        for ln in open(label_path, encoding="utf-8"):
            p = ln.split()
            if len(p) == 5:
                rows.append((int(p[0]), p[1], p[2], p[3], p[4]))
    return rows


def copy_into(split, img_path, label_path, out_dir, used, counts, problems):
    """Copy one image + its label into out_dir/{images,labels}/<split>."""
    stem = stem_of(img_path)
    if stem in used:
        problems.append(f"duplicate basename across sources: {stem}")
        return
    used[stem] = split
    img_out = os.path.join(out_dir, "images", split)
    lbl_out = os.path.join(out_dir, "labels", split)
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)
    shutil.copyfile(img_path, os.path.join(img_out, os.path.basename(img_path)))
    rows = read_rows(label_path)
    with open(os.path.join(lbl_out, stem + ".txt"), "w", encoding="utf-8") as fh:
        for cid, cx, cy, w, h in rows:
            if cid < 0 or cid >= len(CLASS_ORDER):
                problems.append(f"{stem}: class id {cid} out of range")
                continue
            counts[split][cid] += 1
            fh.write(f"{cid} {cx} {cy} {w} {h}\n")


def main():
    ap = argparse.ArgumentParser(description="Assemble the final 5-class dataset from ppe5 + corrected local frames.")
    ap.add_argument("--work-dir", default=None,
                    help="Writeable base (default /content on Colab). Used for --ppe5/--out defaults.")
    ap.add_argument("--ppe5", default=None,
                    help="Existing ppe5 dataset root (default <work-dir>/ppe5).")
    ap.add_argument("--local-train", required=True,
                    help="Folder of corrected local TRAIN frames (images + .txt), e.g. extracted cvat_train.zip/obj_train_data.")
    ap.add_argument("--local-test", required=True,
                    help="Folder of corrected local TEST frames (images + .txt), e.g. extracted cvat_test.zip/obj_train_data.")
    ap.add_argument("--exclude", default=EXCLUDE_FILE,
                    help="Text file of local frame names to leave out of train and "
                         "local_test (default data/local/exclude_frames.txt).")
    ap.add_argument("--out", default=None,
                    help="Output dataset root (default <work-dir>/ppe5_final).")
    ap.add_argument("--sh17-test-frac", type=float, default=0.10,
                    help="Fraction of ppe5 TRAIN carved into the held-out sh17_test split.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--zip-path", default=None,
                    help="Where to write the final zip (default <work-dir>/ppe5_final.zip).")
    ap.add_argument("--no-zip", action="store_true", help="Skip writing the zip.")
    args = ap.parse_args()

    work_dir = os.path.abspath(args.work_dir or default_work_dir())
    ppe5 = os.path.abspath(args.ppe5 or os.path.join(work_dir, "ppe5"))
    out_dir = os.path.abspath(args.out or os.path.join(work_dir, "ppe5_final"))
    zip_path = os.path.abspath(args.zip_path or os.path.join(work_dir, "ppe5_final.zip"))

    ppe5_train = os.path.join(ppe5, "images", "train")
    ppe5_val = os.path.join(ppe5, "images", "val")
    for d in (ppe5_train, ppe5_val):
        if not os.path.isdir(d):
            print(f"ERROR: expected folder not found: {d}")
            sys.exit(2)
    for d in (args.local_train, args.local_test):
        if not os.path.isdir(d):
            print(f"ERROR: local folder not found: {d}")
            sys.exit(2)

    # A missing list or a misspelt name must stop the build, otherwise a bad
    # frame would slip into the dataset unnoticed.
    if not os.path.isfile(args.exclude):
        print(f"ERROR: exclude list not found: {args.exclude}")
        sys.exit(2)
    exclude = read_exclude(args.exclude)
    local_imgs = {"train": list_images(args.local_train),
                  "local_test": list_images(args.local_test)}
    unknown = exclude - {stem_of(p) for imgs in local_imgs.values() for p in imgs}
    if unknown:
        print(f"ERROR: names in the exclude list match no local frame: {sorted(unknown)}")
        sys.exit(2)

    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)

    print("=" * 70)
    print("FINALIZE 5-CLASS DATASET  (from existing ppe5, no raw SH17)")
    print("=" * 70)
    print(f"  ppe5 source : {ppe5}")
    print(f"  local train : {args.local_train}")
    print(f"  local test  : {args.local_test}")
    print(f"  output      : {out_dir}")
    print(f"  sh17_test   : {args.sh17_test_frac:.0%} of ppe5 train, seed {args.seed}")
    print()

    counts = {s: [0] * len(CLASS_ORDER) for s in SPLITS}
    used = {}            # stem -> split (also the leakage guard)
    problems = []

    # 1) carve ppe5 train into train (90%) + sh17_test (10%)
    train_imgs = list_images(ppe5_train)
    rng = random.Random(args.seed)
    rng.shuffle(train_imgs)
    n_holdout = int(round(len(train_imgs) * args.sh17_test_frac))
    sh17_test_imgs = train_imgs[:n_holdout]
    keep_train_imgs = train_imgs[n_holdout:]
    for p in keep_train_imgs:
        copy_into("train", p, label_for(p, os.path.join(ppe5, "labels")), out_dir, used, counts, problems)
    for p in sh17_test_imgs:
        copy_into("sh17_test", p, label_for(p, os.path.join(ppe5, "labels")), out_dir, used, counts, problems)

    # 2) ppe5 val -> val (unchanged)
    for p in list_images(ppe5_val):
        copy_into("val", p, label_for(p, os.path.join(ppe5, "labels")), out_dir, used, counts, problems)

    # 3) corrected local TRAIN -> train ; corrected local TEST -> local_test
    #    (both without the frames named in the exclude list)
    for split, folder in (("train", args.local_train), ("local_test", args.local_test)):
        skipped = [stem_of(p) for p in local_imgs[split] if stem_of(p) in exclude]
        for p in local_imgs[split]:
            if stem_of(p) not in exclude:
                copy_into(split, p, label_for(p, folder), out_dir, used, counts, problems)
        print(f"  excluded from {split}: {len(skipped)} of {len(local_imgs[split])} local frames")
        for name in skipped:
            print(f"      {name}")
    print()

    # ---- data.yaml (self-contained) ----
    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as fh:
        fh.write(f"path: {out_dir}\n")
        fh.write("train: images/train\n")
        fh.write("val: images/val\n")
        fh.write("sh17_test: images/sh17_test\n")
        fh.write("local_test: images/local_test\n")
        fh.write(f"nc: {len(CLASS_ORDER)}\n")
        fh.write("names:\n")
        for i, nm in enumerate(CLASS_ORDER):
            fh.write(f"  {i}: {nm}\n")

    # ---- image counts per split ----
    img_count = {s: len(list_images(os.path.join(out_dir, "images", s))) for s in SPLITS}

    # ---- leakage check across ALL splits, re-read from disk ----
    # Compares file names AND image contents (md5), so the same photo saved
    # under two different names is caught as well.
    names_in, hash_in = {}, {}
    for s in SPLITS:
        files = list_images(os.path.join(out_dir, "images", s))
        names_in[s] = {stem_of(p) for p in files}
        hash_in[s] = {}
        for p in files:
            with open(p, "rb") as fh:
                hash_in[s].setdefault(hashlib.md5(fh.read()).hexdigest(), stem_of(p))
    print("=" * 70)
    print("LEAKAGE CHECK  (file names and image contents, every pair of splits)")
    print("=" * 70)
    leak = False
    for i in range(len(SPLITS)):
        for j in range(i + 1, len(SPLITS)):
            a, b = SPLITS[i], SPLITS[j]
            same_name = names_in[a] & names_in[b]
            same_img = set(hash_in[a]) & set(hash_in[b])
            if same_name or same_img:
                leak = True
                print(f"  LEAK {a} / {b}: {len(same_name)} same name, "
                      f"{len(same_img)} identical image")
                for h in sorted(same_img)[:3]:
                    print(f"       {hash_in[a][h]}  ==  {hash_in[b][h]}")
    if not leak:
        print("  OK: no shared file name and no identical image between any two splits.")
    print()

    # ---- box counts per class per split ----
    print("=" * 70)
    print("BOX COUNTS PER CLASS PER SPLIT")
    print("=" * 70)
    header = "  {:<12}".format("split") + "".join(f"{n:>11}" for n in CLASS_ORDER) + f"{'images':>9}"
    print(header)
    for s in SPLITS:
        line = "  {:<12}".format(s) + "".join(f"{counts[s][i]:>11}" for i in range(len(CLASS_ORDER))) + f"{img_count[s]:>9}"
        print(line)
    print()

    if problems:
        print("PROBLEMS:")
        for p in problems[:20]:
            print("  -", p)
        print(f"  ({len(problems)} total)")

    # ---- zip ----
    if not args.no_zip:
        if os.path.isfile(zip_path):
            os.remove(zip_path)
        base = os.path.basename(out_dir)   # top-level folder inside the zip
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _dirs, files in os.walk(out_dir):
                for f in files:
                    full = os.path.join(root, f)
                    rel = os.path.relpath(full, out_dir)
                    zf.write(full, os.path.join(base, rel))
        print(f"Wrote zip: {zip_path}")

    print(f"data.yaml: {yaml_path}")
    print("DONE.")


if __name__ == "__main__":
    main()
