# Google Colab setup — run the PPE pipeline on Colab (GPU)

Exact notebook cells, in order. Colab's writeable work folder is `/content`
(the scripts default `--work-dir` to it automatically), and training outputs go
to **Google Drive** via `--project` so they survive a disconnect.

> Do this first:
> 1. **Runtime → Change runtime type → GPU** (T4 is fine).
> 2. Put your built dataset zip at **`MyDrive/ppe5_data.zip`** in Google Drive.
>    The zip must contain a top-level `ppe5/` folder (with `images/`, `labels/`,
>    `data.yaml`), so it unzips to `/content/ppe5`.
> 3. Add a Colab **Secret** named **`GITHUB_TOKEN`** (left sidebar → key icon)
>    holding a read-only, this-repo-only token, and enable it for this notebook.

The token is read from Colab Secrets into memory only — it is **never printed
and never written to disk** (passed to git via environment config).

---

## Cell 1 — Mount Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
import os
print("Drive mounted:", os.path.isdir('/content/drive/MyDrive'))
```

## Cell 2 — Unzip the dataset from Drive to /content

```python
import os
ZIP = '/content/drive/MyDrive/ppe5_data.zip'   # <-- your dataset zip in Drive
assert os.path.isfile(ZIP), f"Not found: {ZIP}"
!rm -rf /content/ppe5
!unzip -q -o "{ZIP}" -d /content
# The zip should contain a top-level ppe5/ folder.
print("dataset ready:", os.path.isfile('/content/ppe5/data.yaml'))
```

## Cell 3 — Clone the private repo (token from Colab Secrets)

```python
import os, base64, shutil, subprocess
from google.colab import userdata

REPO = "D4YY4N/PPE_Compliance"
DEST = "/content/PPE_Compliance"
url  = f"https://github.com/{REPO}.git"

token = userdata.get("GITHUB_TOKEN")           # read into memory only
auth  = base64.b64encode(f"x-access-token:{token}".encode()).decode()

os.chdir("/content")
if os.path.exists(DEST):
    shutil.rmtree(DEST)

env = os.environ.copy()
env["GIT_TERMINAL_PROMPT"] = "0"
env["GIT_CONFIG_COUNT"] = "1"
env["GIT_CONFIG_KEY_0"] = "http.extraheader"
env["GIT_CONFIG_VALUE_0"] = f"Authorization: Basic {auth}"   # token NOT in argv

try:
    subprocess.run(["git", "clone", "--depth", "1", url, DEST],
                   check=True, env=env, text=True,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print("Clone OK")
except subprocess.CalledProcessError as e:
    print("Clone failed. git said:\n", e.stderr)   # stderr has no token
    raise SystemExit("Check the GITHUB_TOKEN secret and repo access, then re-run.")
finally:
    token = None; auth = None; env["GIT_CONFIG_VALUE_0"] = ""

os.chdir(DEST)
subprocess.run(["git", "-C", DEST, "log", "--oneline", "-1"])
```

## Cell 4 — Install dependencies (Colab keeps its own GPU torch)

```python
# requirements.txt deliberately excludes torch/torchvision so Colab's own
# preinstalled GPU build is kept.
!pip install -q -r /content/PPE_Compliance/requirements.txt
import torch
print("torch", torch.__version__, "| CUDA", torch.cuda.is_available())
```

## Cell 5 — Fix class imbalance (oversample helmet/vest in TRAIN only)

`--work-dir` defaults to `/content` on Colab, so outputs land there. The
balanced list points at the images in `/content/ppe5`.

```python
!cd /content/PPE_Compliance && python src/fix_imbalance.py \
  --root /content/ppe5 --factor 6
BAL = "/content/data_balanced.yaml"
```

## Cell 6 — Smoke test each model (2 epochs, 5% of data) → outputs to Drive

`--project` points at Drive so weights/logs survive a disconnect; the label
cache is redirected to the local `/content` view automatically (fast, writeable).
If a run is interrupted, re-run the same cell with `--resume` added.

```python
!cd /content/PPE_Compliance && python src/train_detector.py \
  --model yolo11m --smoke --batch 16 \
  --root /content/ppe5 --data /content/data_balanced.yaml \
  --project /content/drive/MyDrive/ppe_runs
```

```python
!cd /content/PPE_Compliance && python src/train_detector.py \
  --model rtdetr-l --smoke --batch 4 \
  --root /content/ppe5 --data /content/data_balanced.yaml \
  --project /content/drive/MyDrive/ppe_runs
```

Best weights land at
`/content/drive/MyDrive/ppe_runs/<model>_smoke/weights/best.pt`. For the full
runs, drop `--smoke` and add `--epochs 50` (one model per cell); evaluate and
benchmark exactly as in `kaggle_setup.md` but with `--data /content/ppe5/data.yaml`.
```
