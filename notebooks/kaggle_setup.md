# Kaggle setup — run the PPE pipeline on Kaggle (GPU)

This file gives you the **exact notebook cells to copy**, in order.

> Do this first:
> 1. Turn the notebook **Accelerator = GPU** on (Settings → Accelerator).
> 2. Attach the **SH17 dataset** to the notebook (Add Input).

The repo is public, so cloning needs no GitHub token.

---

## Cell 1 — Clone (or update) the public repo

```python
import os, shutil, subprocess

REPO = "D4YY4N/PPE_Compliance"
WORK = "/kaggle/working"
DEST = f"{WORK}/PPE_Compliance"

# Stand in a directory we are NOT about to delete (avoids "Unable to read
# current working directory" if a previous run left us inside DEST).
os.makedirs(WORK, exist_ok=True)
os.chdir(WORK)

if os.path.exists(DEST):
    shutil.rmtree(DEST)

# Repo is public, so no token is needed.
subprocess.run(["git", "clone", "--depth", "1",
                f"https://github.com/{REPO}.git", DEST])

os.chdir(DEST)
print("Now in:", os.getcwd())
print("Contents:", os.listdir(DEST))
print("Latest commit:")
subprocess.run(["git", "-C", DEST, "log", "--oneline", "-1"])
```

## Cell 2 — Install dependencies (Kaggle-safe, does NOT touch torch)

```python
# requirements.txt deliberately excludes torch/torchvision so Kaggle's own
# GPU build is kept. -q keeps the log short.
!pip install -q -r /kaggle/working/PPE_Compliance/requirements.txt
print("Dependencies installed.")
```

## Cell 3 — Print Python, torch, and GPU

```python
import sys, torch
print("Python :", sys.version.split()[0])
print("torch  :", torch.__version__)
print("CUDA   :", torch.cuda.is_available())
print("GPU    :", torch.cuda.get_device_name(0) if torch.cuda.is_available()
      else "no GPU — set Accelerator to GPU in notebook settings")
```

## Cell 4a — List `/kaggle/input/` so you can find the SH17 folder name

```python
import os
for root, dirs, files in os.walk("/kaggle/input"):
    depth = root.replace("/kaggle/input", "").count("/")
    if depth <= 2:  # don't print thousands of image files
        print(root)
```

## Cell 4b — Run the SH17 inspector

```python
# EDIT the path below to the SH17 folder shown by Cell 4a
# (the folder that contains data.yaml, or the data.yaml file itself).
SH17_PATH = "/kaggle/input/sh17-dataset"   # <-- change to the real folder name

!cd /kaggle/working/PPE_Compliance && python src/inspect_sh17.py "{SH17_PATH}"
```

## Cell 5 — Zip `results/` for download

```python
import shutil
src = "/kaggle/working/PPE_Compliance/results"
out = "/kaggle/working/results"   # shutil adds the .zip
shutil.make_archive(out, "zip", src)
print("Created:", out + ".zip")
# Download it from the Kaggle notebook's right-hand "Output" / "Data" panel.
```

---

## Checklist — notebook settings

1. Settings → **Accelerator = GPU**.
2. **Add Input** → attach the **SH17** dataset so it appears under
   `/kaggle/input/`.

The repo is public, so no token or Kaggle Secret is needed. Now run Cells 1 → 5
in order.

---

# Task 2 — Train & compare detectors

Prerequisite: the 5-class dataset is attached as a **read-only input** at
`/kaggle/input/datasets/dayyanqazi/ppe5-dataset/ppe5` (it contains `images/`,
`labels/` and `data.yaml`). Its `data.yaml` holds an old absolute `path:`, so we
pass `--root` to override it. Run this cell once to set the paths:

```python
ROOT = "/kaggle/input/datasets/dayyanqazi/ppe5-dataset/ppe5"
DATA = ROOT + "/data.yaml"
BAL  = "/kaggle/working/data_balanced.yaml"
import os; print("ROOT exists:", os.path.isdir(ROOT))
```

With `--root`, `fix_imbalance.py` and `train_detector.py` ignore the stale path
inside `data.yaml` and use `ROOT`. Outputs are written to `/kaggle/working`, and
because `ROOT` is read-only, `train_detector.py` builds a small writeable mirror
there so Ultralytics' label cache is redirected (not written into the read-only
input). Runs save under `/kaggle/working/runs_ppe`.

**Batch-size advice for a Kaggle T4 (16 GB), imgsz 640:**
- `yolo11m` — start at **batch 16** (drop to 8 if you hit out-of-memory).
- `rtdetr-l` — transformer, slower and heavier — start at **batch 4**
  (try 8 only if 4 leaves lots of memory free).
- Keep `device=0` (single GPU) for both so the FPS comparison is fair, even
  though the T4 instance shows 2 GPUs.
- If a session times out mid-train, re-run the SAME full cell with `--resume`
  added — it continues from the last checkpoint under `--project`.

## T2.0 — Check & fix class imbalance (run once, before training)

Measure the balance, then build an oversampled TRAIN list (val/test untouched).
`fix_imbalance.py` writes to `/kaggle/working` and its `train:` list points at
the images in `ROOT`:

```python
!cd /kaggle/working/PPE_Compliance && python src/class_balance.py --data "{DATA}"
```

```python
!cd /kaggle/working/PPE_Compliance && python src/fix_imbalance.py \
  --data "{DATA}" --root "{ROOT}" --factor 6 --out-dir /kaggle/working
```

This writes `/kaggle/working/data_balanced.yaml` (= `BAL`). Train on `BAL`;
evaluate/benchmark still use the original `DATA` so the test split is never
oversampled.

## T2.1 — Smoke test each model (2 epochs, 5% of data)

Run these first to confirm everything wires up (a few minutes each). With
`--root`, `train_detector.py` redirects the label cache to a writeable mirror,
so there is no read-only crash:

```python
!cd /kaggle/working/PPE_Compliance && python src/train_detector.py \
  --model yolo11m --smoke --batch 16 --data "{BAL}" --root "{ROOT}" \
  --project /kaggle/working/runs_ppe
```

```python
!cd /kaggle/working/PPE_Compliance && python src/train_detector.py \
  --model rtdetr-l --smoke --batch 4 --data "{BAL}" --root "{ROOT}" \
  --project /kaggle/working/runs_ppe
```

## T2.2 — Full training (one model per cell)

```python
!cd /kaggle/working/PPE_Compliance && python src/train_detector.py \
  --model yolo11m --epochs 50 --batch 16 --data "{BAL}" --root "{ROOT}" \
  --project /kaggle/working/runs_ppe
```

```python
!cd /kaggle/working/PPE_Compliance && python src/train_detector.py \
  --model rtdetr-l --epochs 50 --batch 4 --data "{BAL}" --root "{ROOT}" \
  --project /kaggle/working/runs_ppe
```

Best weights land at
`/kaggle/working/runs_ppe/<model>/weights/best.pt`.

## T2.3 — Evaluate on the test split (same conf/IoU for both)

Evaluate on the ORIGINAL `DATA` (un-oversampled test split):

```python
!cd /kaggle/working/PPE_Compliance && python src/evaluate.py \
  --weights /kaggle/working/runs_ppe/yolo11m/weights/best.pt \
  --data "{DATA}" --name yolo11m --arch yolo11m
```

```python
!cd /kaggle/working/PPE_Compliance && python src/evaluate.py \
  --weights /kaggle/working/runs_ppe/rtdetr-l/weights/best.pt \
  --data "{DATA}" --name rtdetr-l --arch rtdetr-l
```

## T2.4 — Benchmark FPS (batch 1, same GPU)

```python
!cd /kaggle/working/PPE_Compliance && python src/benchmark_fps.py \
  --weights /kaggle/working/runs_ppe/yolo11m/weights/best.pt \
  --data "{DATA}" --name yolo11m --arch yolo11m
```

```python
!cd /kaggle/working/PPE_Compliance && python src/benchmark_fps.py \
  --weights /kaggle/working/runs_ppe/rtdetr-l/weights/best.pt \
  --data "{DATA}" --name rtdetr-l --arch rtdetr-l
```

## T2.5 — Build the comparison table + trade-off chart

```python
!cd /kaggle/working/PPE_Compliance && python src/compare.py --models yolo11m rtdetr-l
```

Then re-zip `results/` to download the eval/benchmark JSONs, `comparison.csv`,
`comparison.md`, and `tradeoff_map_vs_fps.png`:

```python
import shutil
shutil.make_archive("/kaggle/working/results", "zip", "/kaggle/working/PPE_Compliance/results")
print("Created /kaggle/working/results.zip")
```
