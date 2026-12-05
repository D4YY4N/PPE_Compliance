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
import json
import argparse

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inspect_sh17 import report_environment  # noqa: E402  (prints HW + versions)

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


def load_model(key):
    weights = MODEL_WEIGHTS[key]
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


def main():
    ap = argparse.ArgumentParser(description="Fine-tune one PPE detector.")
    ap.add_argument("--model", required=True, choices=list(MODEL_WEIGHTS),
                    help="Which detector to train.")
    ap.add_argument("--data", default="/kaggle/working/ppe5/data.yaml",
                    help="Path to the 5-class data.yaml.")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16,
                    help="Batch size (set per model; see Kaggle notes).")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--fraction", type=float, default=1.0,
                    help="Fraction of the train set to use (1.0 = all).")
    ap.add_argument("--project", default="/kaggle/working/runs_ppe",
                    help="Folder for weights + logs.")
    ap.add_argument("--name", default=None, help="Run name (default = model).")
    ap.add_argument("--device", default="0", help="GPU device (default 0).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true",
                    help="Resume an interrupted run of the same name.")
    ap.add_argument("--smoke", action="store_true",
                    help="Quick check: 2 epochs on 5%% of the data.")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    report_environment()

    # If the dataset is a read-only Kaggle input, correct the yaml's path:.
    data_yaml = resolve_data_yaml(args.data, args.project)
    print("  NOTE: if the dataset folder is read-only, Ultralytics will print a "
          "'not writeable, cache not saved' WARNING for the label cache. That is "
          "expected and harmless — training continues normally.")

    epochs = args.epochs
    fraction = args.fraction
    name = args.name or args.model
    if args.smoke:
        epochs = 2
        fraction = 0.05
        name = name + "_smoke"

    train_kwargs = dict(
        data=data_yaml,
        epochs=epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        fraction=fraction,
        project=args.project,
        name=name,
        device=args.device,
        seed=args.seed,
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

    model = load_model(args.model)
    results = model.train(**train_kwargs)

    save_dir = getattr(results, "save_dir", os.path.join(args.project, name))
    print("\nDone.")
    print(f"  Weights + logs: {save_dir}")
    print(f"  Best weights:   {os.path.join(str(save_dir), 'weights', 'best.pt')}")


if __name__ == "__main__":
    main()
