# Kaggle setup — run the PPE pipeline on Kaggle (GPU)

This file gives you the **exact notebook cells to copy**, in order, plus a
checklist for creating the GitHub token and adding it to Kaggle Secrets.

> Do this first (see the checklist at the bottom):
> 1. Create a **read-only, this-repo-only** GitHub token.
> 2. Add it to **Kaggle → Add-ons → Secrets** with the name **`GITHUB_TOKEN`**.
> 3. Turn the notebook **Accelerator = GPU** on (Settings → Accelerator).
> 4. Attach the **SH17 dataset** to the notebook (Add Input).

The token is read from Secrets into memory only — it is **never printed and
never written to disk** (not even into the repo's git config).

---

## Cell 1 — Clone (or update) the private repo using the token from Secrets

```python
import os, base64, shutil, subprocess
from kaggle_secrets import UserSecretsClient

REPO = "D4YY4N/PPE_Compliance"
WORK = "/kaggle/working"
DEST = f"{WORK}/PPE_Compliance"
url  = f"https://github.com/{REPO}.git"

# Stand in a directory we are NOT about to delete (avoids "Unable to read
# current working directory" if a previous run left us inside DEST).
os.makedirs(WORK, exist_ok=True)
os.chdir(WORK)

# Read the token into memory. It is passed to git via ENVIRONMENT config vars,
# never as a command-line argument, so it can never show up in a traceback or
# process list, and is never written to disk.
token = UserSecretsClient().get_secret("GITHUB_TOKEN")
auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()

if os.path.exists(DEST):
    shutil.rmtree(DEST)

env = os.environ.copy()
env["GIT_TERMINAL_PROMPT"] = "0"
env["GIT_CONFIG_COUNT"] = "1"
env["GIT_CONFIG_KEY_0"] = "http.extraheader"
env["GIT_CONFIG_VALUE_0"] = f"Authorization: Basic {auth}"

try:
    subprocess.run(
        ["git", "clone", "--depth", "1", url, DEST],
        check=True, env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    print("Clone OK")
except subprocess.CalledProcessError as e:
    # git's stderr does NOT contain the token (it is in env config, not argv).
    print("Clone failed. git said:\n", e.stderr)
    raise SystemExit("Check the token in Kaggle Secrets and repo access, then re-run.")
finally:
    token = None
    auth = None
    env["GIT_CONFIG_VALUE_0"] = ""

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

## Checklist — create the token and add it to Kaggle Secrets

**A. Create a read-only, this-repo-only GitHub token**

1. Go to **GitHub → Settings → Developer settings → Personal access tokens →
   Fine-grained tokens → Generate new token**.
2. **Token name:** e.g. `kaggle-ppe-readonly`. **Expiration:** pick a short one
   (e.g. 30 days).
3. **Resource owner:** your account (`D4YY4N`).
4. **Repository access:** choose **Only select repositories** →
   **`D4YY4N/PPE_Compliance`** only.
5. **Permissions → Repository permissions → Contents:** set to **Read-only**.
   Leave everything else at **No access**.
6. Click **Generate token** and **copy it now** (you won't see it again).

**B. Add it to Kaggle Secrets**

7. Open your Kaggle notebook → **Add-ons** (top menu) → **Secrets**.
8. Click **Add a new secret**. **Label:** `GITHUB_TOKEN`. **Value:** paste the
   token. Save.
9. Make sure the toggle for `GITHUB_TOKEN` is **attached/enabled** for this
   notebook.

**C. Notebook settings**

10. Settings → **Accelerator = GPU**.
11. **Add Input** → attach the **SH17** dataset so it appears under
    `/kaggle/input/`.

Now run Cells 1 → 5 in order.

---

# Task 2 — Train & compare detectors

Prerequisite: the 5-class dataset exists. Two ways to provide it:

- **(A) Build it this session** with `build_dataset.py --out /kaggle/working/ppe5`
  (slow; the working folder is wiped when the session ends).
- **(B) Attach it as a read-only input** (recommended): after building it once,
  save `/kaggle/working/ppe5` as a Kaggle Dataset, then **Add Input** to attach
  it. It appears read-only under `/kaggle/input/...`. No rebuild each session.

Run this cell once to point `DATA` at whichever you used:

```python
import glob
hits = sorted(glob.glob("/kaggle/input/**/data.yaml", recursive=True))
DATA = hits[0] if hits else "/kaggle/working/ppe5/data.yaml"
print("DATA =", DATA)
```

The scripts handle a read-only input automatically: they resolve the dataset
root from where `data.yaml` sits (ignoring the stale `path:` baked in at build
time), `fix_imbalance.py` writes its outputs to `/kaggle/working`, and
`train_detector.py` corrects the yaml path before training. Runs save under
`/kaggle/working/runs_ppe`.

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
`fix_imbalance.py` writes to `/kaggle/working` (so it works with a read-only
input):

```python
!cd /kaggle/working/PPE_Compliance && python src/class_balance.py --data "{DATA}"
```

```python
!cd /kaggle/working/PPE_Compliance && python src/fix_imbalance.py \
  --data "{DATA}" --factor 4 --out-dir /kaggle/working
BAL = "/kaggle/working/data_balanced.yaml"
```

This writes `/kaggle/working/data_balanced.yaml` (its `train:` points at the
images in the input dataset). Train on `BAL`; evaluate/benchmark still use the
original `DATA` so the test split is never oversampled.

## T2.1 — Smoke test each model (2 epochs, 5% of data)

Run these first to confirm everything wires up (a few minutes each). A
`'not writeable, cache not saved'` WARNING is expected with a read-only input —
it is harmless:

```python
!cd /kaggle/working/PPE_Compliance && python src/train_detector.py \
  --model yolo11m --smoke --batch 16 --data "{BAL}" --project /kaggle/working/runs_ppe
```

```python
!cd /kaggle/working/PPE_Compliance && python src/train_detector.py \
  --model rtdetr-l --smoke --batch 4 --data "{BAL}" --project /kaggle/working/runs_ppe
```

## T2.2 — Full training (one model per cell)

```python
!cd /kaggle/working/PPE_Compliance && python src/train_detector.py \
  --model yolo11m --epochs 50 --batch 16 --data "{BAL}" --project /kaggle/working/runs_ppe
```

```python
!cd /kaggle/working/PPE_Compliance && python src/train_detector.py \
  --model rtdetr-l --epochs 50 --batch 4 --data "{BAL}" --project /kaggle/working/runs_ppe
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
