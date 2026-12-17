"""
robustness.py  —  Deliverable 2: how well does the model hold up in bad conditions?

Makes corrupted copies of the test images (low light, motion blur, sensor noise),
scores the model on each with the same settings as evaluate.py (conf 0.25,
IoU 0.5), and reports recall per class per condition. With --fix it also scores
the corrupted images after the matching clean-up step from ppe_core.enhance()
(the same function the live pipeline can apply with --enhance), to show whether
the fix recovers the lost recall.

Corruptions (fixed seed 42, so every run makes the same images):
    low_light   : gamma 1.5 darkening to ~35% brightness + Gaussian noise sigma 6
    motion_blur : horizontal blur, kernel length 2% of the image width (min 9 px)
    noise       : Gaussian noise sigma 25

Example:
    python src/robustness.py --weights weights/optimized/yolo11m_final_50ep_int8_416_openvino_model ^
        --imgsz 416 --splits local_test sh17_test --fix

Results: results/robustness_<name>.json and a printed table.
Compatible with Python 3.11+.
"""

import os
import sys
import json
import glob
import shutil
import argparse

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import cv2
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppe_core import enhance, load_model                    # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
SEED = 42
CONDITIONS = ("clean", "low_light", "motion_blur", "noise")
FIX_FOR = {"clean": ["denoise", "auto"], "low_light": ["low_light", "denoise", "auto"],
           "motion_blur": ["sharpen", "auto"], "noise": ["denoise", "auto"]}


def corrupt(img, cond, rng):
    """Return a damaged copy of img. Work in 0..1 floats so noise can be added,
    then convert back to 8-bit."""
    if cond == "clean":
        return img
    f = img.astype(np.float32) / 255.0
    if cond == "low_light":
        # darker (gamma 1.5, 35% of the light) + a little sensor grain, like a dusk camera
        f = 0.35 * np.power(f, 1.5) + rng.normal(0, 6 / 255.0, f.shape)
    elif cond == "noise":
        f = f + rng.normal(0, 25 / 255.0, f.shape)
    elif cond == "motion_blur":
        # a horizontal line kernel smears every pixel sideways = camera/worker moving
        k = max(9, int(round(0.02 * img.shape[1])) | 1)
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        return cv2.filter2D(img, -1, kernel)
    return np.clip(f * 255.0, 0, 255).astype(np.uint8)


def build_split(src_root, split, cond, fix, out_root):
    """Write corrupted (and optionally fixed) images + copied labels; return image dir."""
    tag = cond + (f"+{fix}" if fix else "")
    img_out = os.path.join(out_root, tag, "images", split)
    lbl_out = os.path.join(out_root, tag, "labels", split)
    if os.path.isdir(img_out) and os.listdir(img_out):     # already made earlier: reuse
        return img_out
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)
    rng = np.random.default_rng(SEED)        # same seed -> identical noise every run
    for p in sorted(glob.glob(os.path.join(src_root, "images", split, "*"))):
        img = cv2.imread(p)
        if img is None:
            continue
        out = corrupt(img, cond, rng)
        if fix:                              # the clean-up the live pipeline would apply
            out = enhance(out, fix)
        name = os.path.splitext(os.path.basename(p))[0]
        cv2.imwrite(os.path.join(img_out, name + ".jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lbl = os.path.join(src_root, "labels", split, name + ".txt")
        if os.path.isfile(lbl):
            shutil.copy(lbl, os.path.join(lbl_out, name + ".txt"))
    return img_out


def score(model, img_dir, names, imgsz, conf, iou, work):
    """mAP and per-class recall on one image folder, scored exactly like evaluate.py
    (a tiny yaml points Ultralytics' validator at the folder)."""
    root = os.path.dirname(os.path.dirname(img_dir))
    rel = os.path.relpath(img_dir, root).replace("\\", "/")
    y = os.path.join(work, "robust_eval.yaml")
    with open(y, "w", encoding="utf-8") as fh:
        yaml.safe_dump({"path": root.replace("\\", "/"), "train": rel, "val": rel,
                        "names": names}, fh, sort_keys=False)
    m = model.val(data=y, split="val", conf=conf, iou=iou, imgsz=imgsz, device="cpu",
                  plots=False, verbose=False, batch=1)
    b = m.box
    per = {names[int(c)]: round(float(b.r[i]), 3) for i, c in enumerate(b.ap_class_index)}
    return {"map50": round(float(b.map50), 3), "map50_95": round(float(b.map), 3), "recall": per}


def main():
    ap = argparse.ArgumentParser(description="Score the model on corrupted test images.")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=os.path.join(PROJECT_ROOT, "data", "local", "ppe5_local.yaml"))
    ap.add_argument("--splits", nargs="+", default=["local_test", "sh17_test"])
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--fix", action="store_true", help="Also score each corruption after its clean-up step.")
    ap.add_argument("--fixes", nargs="+", default=["denoise", "auto", "low_light", "sharpen"],
                    help="Which clean-up steps --fix tries (see ppe_core.enhance).")
    ap.add_argument("--skip-plain", action="store_true",
                    help="Only score the fixed versions (the plain ones were scored before).")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--work-dir", default=os.path.join(PROJECT_ROOT, "data", "local", "robustness"))
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.data, encoding="utf-8"))
    src_root = cfg["path"]
    names = {int(k): v for k, v in cfg["names"].items()}
    model = load_model(args.weights)
    name = args.name or os.path.basename(args.weights.rstrip("/\\")).replace(".pt", "")
    os.makedirs(args.work_dir, exist_ok=True)

    # list of (condition, clean-up or None) pairs to score
    runs = []
    for cond in args.conditions:
        if not args.skip_plain:
            runs.append((cond, None))
        if args.fix:
            runs += [(cond, f) for f in FIX_FOR.get(cond, []) if f in args.fixes]

    out = {"weights": os.path.abspath(args.weights), "imgsz": args.imgsz, "conf": args.conf,
           "iou": args.iou, "seed": SEED, "results": {}}
    for split in args.splits:
        out["results"][split] = {}
        for cond, fix in runs:
            tag = cond + (f"+{fix}" if fix else "")
            img_dir = build_split(src_root, split, cond, fix, args.work_dir)
            r = score(model, img_dir, names, args.imgsz, args.conf, args.iou, args.work_dir)
            out["results"][split][tag] = r
            rec = "  ".join(f"{k}={v:.3f}" for k, v in r["recall"].items())
            print(f"[{split:10s}] {tag:22s} mAP50={r['map50']:.3f}  {rec}", flush=True)

    path = os.path.join(RESULTS_DIR, f"robustness_{name}.json")
    if os.path.isfile(path):                      # keep earlier scores, add/replace these
        old = json.load(open(path, encoding="utf-8"))
        for split, d in old.get("results", {}).items():
            for tag, r in d.items():
                out["results"].setdefault(split, {}).setdefault(tag, r)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"Saved -> {path}")


if __name__ == "__main__":
    main()
