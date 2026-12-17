"""
benchmark_fps.py  —  Deliverable 1, Task 2: measure inference speed.

Measures how fast one trained model runs on the GPU at batch size 1, imgsz 640,
with a warm-up and over at least 200 images (so the number is stable). It reports
two FPS figures: PURE model FPS (the network forward pass only) and END-TO-END
FPS (including image preprocessing and NMS post-processing), because the
end-to-end number is what a real-time deployment actually gets. Results are saved
to results/benchmark_<model>.json.

Compatible with Python 3.11-3.13.
"""

import os
import sys
import json
import glob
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
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_model(weights, arch=None):
    is_rtdetr = "rtdetr" in (arch or os.path.basename(weights)).lower()
    if is_rtdetr:
        from ultralytics import RTDETR
        return RTDETR(weights)
    from ultralytics import YOLO
    return YOLO(weights)


def resolve_data_yaml(data_arg, workdir):
    """If the dataset is a read-only Kaggle/Colab input, the path: baked into
    data.yaml no longer exists; point it at the folder the yaml sits in and write
    a corrected copy into workdir. Valid path: is used unchanged."""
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
    print(f"  data.yaml path: '{p}' not on disk -> using resolved copy: {fixed}")
    return fixed


def gather_images(data_yaml, source, need):
    if source:
        imgs = []
        for ext in IMG_EXTS:
            imgs.extend(glob.glob(os.path.join(source, "**", "*" + ext), recursive=True))
        return sorted(imgs)
    # else pull from data.yaml, preferring splits that have enough images
    with open(data_yaml, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    root = cfg.get("path", os.path.dirname(os.path.abspath(data_yaml)))
    collected = []
    for split in ("val", "train", "test"):
        rel = cfg.get(split)
        if not rel:
            continue
        d = rel if os.path.isabs(rel) else os.path.join(root, rel)
        for ext in IMG_EXTS:
            collected.extend(glob.glob(os.path.join(d, "**", "*" + ext), recursive=True))
        if len(collected) >= need:
            break
    return sorted(collected)


def main():
    ap = argparse.ArgumentParser(description="Benchmark detector FPS.")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--work-dir", default=None,
                    help="Writeable base folder (default: /kaggle/working on Kaggle, "
                         "/content on Colab). Used for --data default and temp files.")
    ap.add_argument("--data", default=None,
                    help="Path to data.yaml (default: <work-dir>/ppe5/data.yaml).")
    ap.add_argument("--name", default=None)
    ap.add_argument("--arch", default=None, choices=[None, "yolo11m", "rtdetr-l"])
    ap.add_argument("--source", default=None, help="Folder of images (else from data.yaml).")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--num-images", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=15)
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    report_environment()

    name = args.name or os.path.splitext(os.path.basename(args.weights))[0]
    work_dir = args.work_dir or default_work_dir()
    data_arg = args.data or os.path.join(work_dir, "ppe5", "data.yaml")
    data_yaml = resolve_data_yaml(data_arg, work_dir) if not args.source else args.source
    images = gather_images(data_yaml, args.source, args.num_images + args.warmup)
    if len(images) < args.warmup + 10:
        print(f"ERROR: found only {len(images)} images; need more to benchmark.")
        sys.exit(2)
    images = images[: args.num_images + args.warmup]

    model = load_model(args.weights, args.arch)

    print("=" * 70)
    print(f"BENCHMARK {name}  (batch=1, imgsz={args.imgsz}, "
          f"{args.num_images} images + {args.warmup} warm-up)")
    print("=" * 70)

    # Warm-up (not timed): the first runs are slow while memory and kernels are set up
    for p in images[: args.warmup]:
        model.predict(p, imgsz=args.imgsz, device=args.device, verbose=False)

    pre = inf = post = 0.0
    n = 0
    for p in images[args.warmup:]:
        r = model.predict(p, imgsz=args.imgsz, device=args.device, verbose=False)
        speed = r[0].speed            # ms: {'preprocess','inference','postprocess'}
        pre += speed.get("preprocess", 0.0)
        inf += speed.get("inference", 0.0)
        post += speed.get("postprocess", 0.0)
        n += 1

    # pure model FPS = network only; end-to-end FPS also counts resizing + NMS
    avg_pre, avg_inf, avg_post = pre / n, inf / n, post / n
    e2e_ms = avg_pre + avg_inf + avg_post
    out = {
        "model": name,
        "weights": os.path.abspath(args.weights),
        "device": args.device,
        "imgsz": args.imgsz,
        "num_images": n,
        "avg_preprocess_ms": round(avg_pre, 3),
        "avg_inference_ms": round(avg_inf, 3),
        "avg_postprocess_ms": round(avg_post, 3),
        "pure_model_fps": round(1000.0 / avg_inf, 2) if avg_inf else None,
        "end_to_end_fps": round(1000.0 / e2e_ms, 2) if e2e_ms else None,
    }
    out_path = os.path.join(RESULTS_DIR, f"benchmark_{name}.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    print(f"  avg inference : {avg_inf:.2f} ms  -> pure model FPS  = {out['pure_model_fps']}")
    print(f"  avg end-to-end: {e2e_ms:.2f} ms  -> end-to-end FPS = {out['end_to_end_fps']}")
    print(f"  (preprocess {avg_pre:.2f} ms, postprocess/NMS {avg_post:.2f} ms)")
    print(f"  Saved -> {out_path}")


if __name__ == "__main__":
    main()
