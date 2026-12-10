"""
train_detector.py  —  Deliverable 1, Task 2: fine-tune ONE detector.

Fine-tunes either yolo11m (one-stage CNN) or rtdetr-l (transformer) on the
5-class PPE dataset, through Ultralytics. Both models are trained with the SAME
settings (imgsz 640, same epochs, seed 42, same augmentation, same data) so the
Task-2 comparison is fair. Weights and logs go under --project with resume
support, so a timed-out Kaggle session can be continued. The exact settings are
saved to results/train_<model>_config.json for the record.

Run one model per cell. Smoke-test first with --smoke (2 epochs, 5% of data).

Compatible with Python 3.11-3.13.
"""

import os
import sys
import glob
import json
import shutil
import argparse

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inspect_sh17 import report_environment, default_work_dir  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

MODEL_WEIGHTS = {"yolo11m": "yolo11m.pt", "rtdetr-l": "rtdetr-l.pt"}

# Identical augmentation for BOTH models (fairness). These mirror Ultralytics'
# standard detection defaults, pinned here so neither model gets a different set.
AUG = dict(
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0,
    flipud=0.0, fliplr=0.5, mosaic=1.0, mixup=0.0, copy_paste=0.0,
)


def load_model(key, weights=None):
    weights = weights or MODEL_WEIGHTS[key]
    if "rtdetr" in key.lower():
        from ultralytics import RTDETR
        return RTDETR(weights)
    from ultralytics import YOLO
    return YOLO(weights)


def resolve_data_yaml(data_arg, workdir):
    """Ultralytics reads the yaml's own path: to find images. When the dataset
    is attached as a READ-ONLY Kaggle input, the path: written at build time
    (e.g. /kaggle/working/ppe5) no longer exists, so point it at the folder the
    yaml actually sits in and write a corrected copy to a writeable folder. If
    path: is already valid (local run, or a balanced yaml), use it unchanged."""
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
    print(f"  data.yaml path: '{p}' is not on disk -> wrote resolved copy: {fixed}")
    return fixed


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def is_dir_writeable(d):
    """True if we can create a file in directory d."""
    try:
        probe = os.path.join(d, ".ppe_write_probe")
        with open(probe, "w"):
            pass
        os.remove(probe)
        return True
    except Exception:
        return False


def _image_to_label(img_path):
    """images/ -> labels/, .<ext> -> .txt (same rule Ultralytics uses)."""
    p = img_path.replace("\\", "/")
    if "/images/" in p:
        p = p.replace("/images/", "/labels/", 1)
    return os.path.splitext(p)[0] + ".txt"


def _link_or_copy(src, dst):
    """Symlink src->dst (cheap); fall back to copying if symlinks are refused."""
    if os.path.lexists(dst):
        os.remove(dst)
    try:
        os.symlink(src, dst)
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)


def build_writeable_view(train_lines, split_dirs, names, view_dir):
    """Build a writeable mirror so Ultralytics can save its label cache.

    The images live in a read-only input, so we create <view_dir>/images/<split>
    as symlinks to the real images and <view_dir>/labels/<split> as REAL copies
    of the tiny label files. Because Ultralytics derives each label path (and the
    .cache next to it) from the image path by swapping images/ -> labels/, the
    cache now lands in the writeable view instead of the read-only input.

    train_lines keeps duplicates (that is how oversampling works); every other
    split is taken from its images directory. Returns the view data.yaml path.
    """
    def _mirror(split, image_paths):
        img_dir = os.path.join(view_dir, "images", split)
        lbl_dir = os.path.join(view_dir, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        seen = {}
        for src in image_paths:
            base = os.path.basename(src)
            if base not in seen:
                _link_or_copy(os.path.abspath(src), os.path.join(img_dir, base))
                src_lbl = _image_to_label(src)
                dst_lbl = os.path.join(lbl_dir, os.path.splitext(base)[0] + ".txt")
                if os.path.isfile(src_lbl):
                    shutil.copy2(src_lbl, dst_lbl)
                else:
                    open(dst_lbl, "w").close()
                seen[base] = os.path.join("images", split, base)
        return [seen[os.path.basename(s)] for s in image_paths]  # view-relative

    os.makedirs(view_dir, exist_ok=True)

    # train: preserve order AND duplicates so oversampling survives.
    train_rel = _mirror("train", train_lines)
    train_list = os.path.join(view_dir, "train_view.txt")
    with open(train_list, "w", encoding="utf-8") as fh:
        for rel in train_rel:
            fh.write(os.path.join(view_dir, rel) + "\n")

    yaml_entries = {"train": train_list}
    for split in ("val", "test"):
        d = split_dirs.get(split)
        imgs = []
        if d and os.path.isdir(d):
            for ext in IMG_EXTS:
                imgs.extend(glob.glob(os.path.join(d, "**", "*" + ext), recursive=True))
        if imgs:
            _mirror(split, sorted(imgs))
            yaml_entries[split] = f"images/{split}"

    view_yaml = os.path.join(view_dir, "data_view.yaml")
    with open(view_yaml, "w", encoding="utf-8") as fh:
        fh.write(f"path: {view_dir}\n")
        for k in ("train", "val", "test"):
            if k in yaml_entries:
                fh.write(f"{k}: {yaml_entries[k]}\n")
        fh.write(f"nc: {len(names)}\n")
        fh.write("names:\n")
        for i in sorted(names):
            fh.write(f"  {i}: {names[i]}\n")
    return view_yaml


def prepare_training_data(data_arg, root, workdir):
    """Decide the data.yaml to actually train on when --root is given.

    Ignores whatever path: is inside the original data.yaml and uses --root.
    If --root is writeable, just rewrite a corrected yaml (cache saves fine).
    If --root is read-only (a Kaggle input), build a writeable view so the label
    cache can be redirected there instead of crashing or being recomputed.
    """
    root = os.path.abspath(root)
    with open(os.path.abspath(data_arg), "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    raw = cfg.get("names", {})
    names = ({i: n for i, n in enumerate(raw)} if isinstance(raw, list)
             else {int(k): v for k, v in raw.items()})

    # Resolve the TRAIN entry against --root. An absolute .txt is the balanced
    # oversampled list; otherwise use <root>/images/train.
    train_entry = cfg.get("train", "images/train")
    if isinstance(train_entry, str) and train_entry.lower().endswith(".txt") \
            and os.path.isabs(train_entry) and os.path.isfile(train_entry):
        with open(train_entry, "r", encoding="utf-8") as fh:
            train_lines = [ln.strip() for ln in fh if ln.strip()]
    else:
        td = os.path.join(root, "images", "train")
        train_lines = []
        for ext in IMG_EXTS:
            train_lines.extend(glob.glob(os.path.join(td, "**", "*" + ext),
                                         recursive=True))
        train_lines = sorted(train_lines)

    split_dirs = {"val": os.path.join(root, "images", "val"),
                  "test": os.path.join(root, "images", "test")}

    labels_root = os.path.join(root, "labels")
    writeable = is_dir_writeable(labels_root if os.path.isdir(labels_root) else root)

    os.makedirs(workdir, exist_ok=True)
    if writeable:
        fixed = os.path.join(workdir, "data_root.yaml")
        with open(fixed, "w", encoding="utf-8") as fh:
            fh.write(f"path: {root}\n")
            fh.write(f"train: {cfg.get('train', 'images/train')}\n")
            fh.write(f"val: {cfg.get('val', 'images/val')}\n")
            fh.write(f"test: {cfg.get('test', 'images/test')}\n")
            fh.write(f"nc: {len(names)}\n")
            fh.write("names:\n")
            for i in sorted(names):
                fh.write(f"  {i}: {names[i]}\n")
        print(f"  --root is writeable; training on corrected yaml: {fixed}")
        return fixed

    view_dir = os.path.join(workdir, "ppe5_view")
    print(f"  --root is READ-ONLY; building writeable label-cache view at {view_dir} ...")
    view_yaml = build_writeable_view(train_lines, split_dirs, names, view_dir)
    print(f"  cache will be written under {view_dir}/labels/  (not the read-only input)")
    print(f"  training on view yaml: {view_yaml}")
    return view_yaml


def main():
    ap = argparse.ArgumentParser(description="Fine-tune one PPE detector.")
    ap.add_argument("--model", required=True, choices=list(MODEL_WEIGHTS),
                    help="Which detector to train.")
    ap.add_argument("--work-dir", default=None,
                    help="Writeable base folder (default: /kaggle/working on Kaggle, "
                         "/content on Colab). Used for --data/--project defaults and "
                         "for the writeable label-cache view (kept local, not on Drive).")
    ap.add_argument("--data", default=None,
                    help="Path to the 5-class data.yaml (default: <work-dir>/ppe5/data.yaml).")
    ap.add_argument("--root", default=None,
                    help="Dataset location (folder with images/ and labels/). When "
                         "given, ANY path inside data.yaml is ignored and this is "
                         "used; a read-only --root triggers a writeable cache view.")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16,
                    help="Batch size (set per model; see Kaggle notes).")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--fraction", type=float, default=1.0,
                    help="Fraction of the train set to use (1.0 = all).")
    ap.add_argument("--project", default=None,
                    help="Folder for weights + logs (default: <work-dir>/runs_ppe). "
                         "Point this at Google Drive so runs survive a disconnect.")
    ap.add_argument("--name", default=None, help="Run name (default = model).")
    ap.add_argument("--device", default="0", help="GPU device (default 0).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2,
                    help="Dataloader workers (default 2; Colab has 2 CPU cores).")
    ap.add_argument("--patience", type=int, default=10,
                    help="Early-stopping patience in epochs (default 10).")
    ap.add_argument("--save-period", type=int, default=1,
                    help="Save a checkpoint every N epochs (default 1 = every epoch, "
                         "so a Drive --project loses nothing on disconnect; -1 off).")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                    help="Mixed precision training (default on; --no-amp to disable).")
    ap.add_argument("--cache", choices=["none", "ram", "disk"], default="none",
                    help="Image cache. 'ram' is fastest but memory-hungry; keep 'none' "
                         "unless RAM allows (do not exceed ~10 GB).")
    ap.add_argument("--resume", action="store_true",
                    help="Resume an interrupted run of the same name.")
    ap.add_argument("--smoke", action="store_true",
                    help="Quick check: 2 epochs on 5%% of the data.")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    report_environment()

    work_dir = os.path.abspath(args.work_dir or default_work_dir())
    data_arg = args.data or os.path.join(work_dir, "ppe5", "data.yaml")
    project = args.project or os.path.join(work_dir, "runs_ppe")

    # Choose the data.yaml to train on. With --root we ignore the yaml's own
    # path: and use --root, building a writeable label-cache view if it is
    # read-only. Without --root we just correct a stale path: if needed. The
    # view/temp yamls go in the LOCAL work_dir (fast; symlinks work there),
    # never in --project, which may be a slow Drive mount with no symlinks.
    if args.root:
        data_yaml = prepare_training_data(data_arg, args.root, work_dir)
    else:
        data_yaml = resolve_data_yaml(data_arg, work_dir)
    print("  NOTE: a read-only dataset folder can make Ultralytics print a "
          "'not writeable, cache not saved' WARNING; with --root the cache is "
          "redirected to a writeable view, so this is harmless either way.")

    epochs = args.epochs
    fraction = args.fraction
    name = args.name or args.model
    if args.smoke:
        epochs = 2
        fraction = 0.05
        name = name + "_smoke"

    # Schedule knobs derived from epochs, identical for both models:
    #   close_mosaic = max(1, epochs // 5)   (e.g. 2 for 10 epochs)
    #   warmup_epochs = 1 for short runs (<= 15 epochs), else Ultralytics' 3
    close_mosaic = max(1, epochs // 5)
    warmup_epochs = 1.0 if epochs <= 15 else 3.0

    train_kwargs = dict(
        data=data_yaml,
        epochs=epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        fraction=fraction,
        project=project,
        name=name,
        device=args.device,
        seed=args.seed,
        workers=args.workers,
        patience=args.patience,
        save_period=args.save_period,
        amp=args.amp,
        cache=(False if args.cache == "none" else args.cache),
        close_mosaic=close_mosaic,
        warmup_epochs=warmup_epochs,
        exist_ok=True,
        resume=args.resume,
        plots=True,
        verbose=True,
        **AUG,
    )

    # Save the exact settings BEFORE training, so the record exists even if the
    # session later times out.
    cfg_path = os.path.join(RESULTS_DIR, f"train_{args.model}_config.json")
    with open(cfg_path, "w", encoding="utf-8") as fh:
        json.dump({"model": args.model,
                   "weights_init": MODEL_WEIGHTS[args.model],
                   "train_kwargs": train_kwargs}, fh, indent=2)
    print(f"Saved settings -> {cfg_path}")

    print("=" * 70)
    print(f"TRAINING {args.model}  (epochs={epochs}, fraction={fraction}, "
          f"batch={args.batch}, imgsz={args.imgsz})")
    print("=" * 70)

    # To resume, Ultralytics must be handed the run's own last.pt. Given the
    # stock pretrained weights it silently restarts from epoch 1 and overwrites
    # the saved run.
    last_pt = os.path.join(project, name, "weights", "last.pt")
    if args.resume and os.path.isfile(last_pt):
        print(f"  resuming from {last_pt}")
        model = load_model(args.model, last_pt)
    else:
        if args.resume:
            print(f"  --resume given but no checkpoint at {last_pt}; starting fresh")
            train_kwargs["resume"] = False
        model = load_model(args.model)
    results = model.train(**train_kwargs)

    save_dir = getattr(results, "save_dir", os.path.join(project, name))
    print("\nDone.")
    print(f"  Weights + logs: {save_dir}")
    print(f"  Best weights:   {os.path.join(str(save_dir), 'weights', 'best.pt')}")


if __name__ == "__main__":
    main()
