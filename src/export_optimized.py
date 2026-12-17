"""
export_optimized.py  —  Deliverable 2: make CPU-friendly versions of a trained model.

Exports one Ultralytics .pt model to OpenVINO (FP32 and/or INT8) and/or ONNX at
one or more input sizes. INT8 needs a few hundred calibration images: they come
from the 'val' split of --data (never the test splits).

Each export is saved as weights/optimized/<stem>_<precision>_<imgsz>_openvino_model (a folder) or
<stem>_fp32_<imgsz>.onnx, and a line is added to
weights/optimized/exports.json with the settings used.

Examples:
    python src/export_optimized.py --weights weights/yolo11m_final_50ep.pt ^
        --data data/local/ppe5_local.yaml --variants openvino-fp32-640 openvino-int8-640 ^
        openvino-int8-480 openvino-int8-416

Compatible with Python 3.11+.
"""

import os
import sys
import json
import time
import shutil
import argparse

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(PROJECT_ROOT, "weights", "optimized")
SEED = 42


def parse_variant(v):
    """'openvino-int8-416' -> ('openvino', 'int8', 416)."""
    fmt, prec, size = v.lower().split("-")
    if fmt not in ("openvino", "onnx") or prec not in ("fp32", "fp16", "int8"):
        raise ValueError(f"bad variant {v!r}; use e.g. openvino-int8-416 or onnx-fp32-640")
    if fmt == "onnx" and prec != "fp32":
        raise ValueError("ONNX export here is FP32 only")
    return fmt, prec, int(size)


def main():
    ap = argparse.ArgumentParser(description="Export a trained model to OpenVINO/ONNX for CPU.")
    ap.add_argument("--weights", required=True, help="Trained .pt model.")
    ap.add_argument("--data", default=os.path.join(PROJECT_ROOT, "data", "local", "ppe5_local.yaml"),
                    help="Dataset yaml; its 'val' images calibrate INT8.")
    ap.add_argument("--variants", nargs="+", default=["openvino-int8-416"],
                    help="format-precision-imgsz, e.g. openvino-fp32-640 openvino-int8-416 onnx-fp32-640")
    ap.add_argument("--calib-fraction", type=float, default=0.2,
                    help="Fraction of the val split used for INT8 calibration (0.2 of 1620 = 324).")
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()

    from ultralytics import YOLO
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.weights))[0]
    log_path = os.path.join(args.out_dir, "exports.json")
    log = json.load(open(log_path, encoding="utf-8")) if os.path.isfile(log_path) else []

    for v in args.variants:
        fmt, prec, size = parse_variant(v)
        # Ultralytics recognises an OpenVINO model by the folder suffix "_openvino_model"
        name = f"{stem}_{prec}_{size}" + ("_openvino_model" if fmt == "openvino" else "")
        dest = os.path.join(args.out_dir, name + (".onnx" if fmt == "onnx" else ""))
        if os.path.exists(dest):
            print(f"[skip] {dest} already exists")
            continue
        print(f"[export] {name} ...")
        t0 = time.time()
        model = YOLO(args.weights)
        # fixed input size and batch 1 = what one live camera needs, and fastest on CPU
        kw = dict(format=fmt, imgsz=size, dynamic=False, batch=1)
        if prec == "int8":
            # INT8 stores weights as 8-bit integers; NNCF looks at ~300 validation
            # images to choose the scale of each layer so accuracy is kept
            kw.update(int8=True, data=args.data, fraction=args.calib_fraction)
        elif prec == "fp16":
            kw.update(half=True)
        out = model.export(**kw)
        shutil.move(str(out), dest)          # Ultralytics writes next to the .pt; move it
        secs = round(time.time() - t0, 1)
        log.append({"name": name, "path": os.path.relpath(dest, PROJECT_ROOT), "source": args.weights,
                    "format": fmt, "precision": prec, "imgsz": size, "seed": SEED,
                    "calibration": ({"data": args.data, "split": "val", "fraction": args.calib_fraction}
                                    if prec == "int8" else None),
                    "export_seconds": secs})
        with open(log_path, "w", encoding="utf-8") as fh:
            json.dump(log, fh, indent=2)
        print(f"[done] {dest}  ({secs}s)")


if __name__ == "__main__":
    main()
