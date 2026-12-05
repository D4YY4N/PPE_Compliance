# Colab — one resumable runner (Deliverable 1, Stage 1)

Run these cells top to bottom on a **Colab GPU** runtime (Runtime → Change
runtime type → GPU). Every stage **skips itself if its output already exists on
Drive**, so after a disconnect you just re-run from the top and it continues.
All training outputs are written to a **Drive** project folder so nothing is
lost. Needs: `MyDrive/ppe5_data.zip` (contains a top-level `ppe5/` folder) and a
Colab Secret **`GITHUB_TOKEN`** (read-only, this-repo).

---

## Cell 1 — Paths & settings (edit here if needed)

```python
import os
DRIVE   = "/content/drive/MyDrive"
PROJECT = f"{DRIVE}/ppe_runs"            # training weights/logs (survive disconnect)
RES_DR  = f"{DRIVE}/ppe_results"         # eval/benchmark/compare JSONs backup
ZIP     = f"{DRIVE}/ppe5_data.zip"       # your dataset zip in Drive
ROOT    = "/content/ppe5"                # unzipped dataset (read while training)
DATA    = f"{ROOT}/data.yaml"
BAL     = "/content/data_balanced.yaml"  # written by fix_imbalance (local work-dir)
TRAIN_LIST = "/content/train_balanced.txt"
REPO    = "D4YY4N/PPE_Compliance"
CODE    = "/content/PPE_Compliance"

EXPECTED_TRAIN = 8589     # expected balanced train image count
BARE_TRAIN     = 6479     # un-rebalanced count: if we see this, rebalance failed
EPOCHS         = 50       # <-- set from the smoke-test timing (GATE 1) so each
                          #     model finishes in < 3 hours; keep SAME for both
BATCH = {"yolo11m": 16, "rtdetr-l": 4}
print("settings loaded")
```

## Cell 2 — Mount Drive

```python
from google.colab import drive
drive.mount('/content/drive')
os.makedirs(PROJECT, exist_ok=True); os.makedirs(RES_DR, exist_ok=True)
print("Drive mounted:", os.path.isdir(DRIVE))
```

## Cell 3 — Unzip dataset (skips if already unzipped)

```python
if os.path.isfile(DATA):
    print("ppe5 already present, skip unzip")
else:
    assert os.path.isfile(ZIP), f"Missing dataset zip: {ZIP}"
    !rm -rf {ROOT}
    !unzip -q -o "{ZIP}" -d /content
print("dataset ready:", os.path.isfile(DATA))
```

## Cell 4 — Clone or update the repo (token from Colab Secrets)

```python
import base64, shutil, subprocess
from google.colab import userdata
token = userdata.get("GITHUB_TOKEN")
auth  = base64.b64encode(f"x-access-token:{token}".encode()).decode()
env = os.environ.copy()
env["GIT_TERMINAL_PROMPT"] = "0"; env["GIT_CONFIG_COUNT"] = "1"
env["GIT_CONFIG_KEY_0"] = "http.extraheader"
env["GIT_CONFIG_VALUE_0"] = f"Authorization: Basic {auth}"   # token NOT in argv
try:
    if os.path.isdir(CODE):
        subprocess.run(["git","-C",CODE,"pull","--ff-only"], check=True, env=env,
                       text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print("repo updated")
    else:
        subprocess.run(["git","clone","--depth","1",
                        f"https://github.com/{REPO}.git", CODE], check=True, env=env,
                       text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print("repo cloned")
except subprocess.CalledProcessError as e:
    print("git failed:\n", e.stderr); raise SystemExit("Check GITHUB_TOKEN / access.")
finally:
    token=None; auth=None; env["GIT_CONFIG_VALUE_0"]=""
subprocess.run(["git","-C",CODE,"log","--oneline","-1"])
```

## Cell 5 — Install deps + print hardware/versions

```python
!pip install -q -r {CODE}/requirements.txt
import torch
print("torch", torch.__version__, "| CUDA", torch.cuda.is_available(),
      "| GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
```

## Cell 6 — Rebalance (factor 6) + verify the training image count

```python
if os.path.isfile(BAL) and os.path.isfile(TRAIN_LIST):
    print("data_balanced.yaml exists, skip fix_imbalance")
else:
    !cd {CODE} && python src/fix_imbalance.py --root {ROOT} --factor 6 --work-dir /content

n_train = len(open(TRAIN_LIST).read().split())
print("training image count (balanced):", n_train)
assert n_train != BARE_TRAIN, (
    f"STOP: count == {BARE_TRAIN} means rebalancing did NOT apply.")
if n_train != EXPECTED_TRAIN:
    print(f"WARNING: expected ~{EXPECTED_TRAIN}, got {n_train} — check before training.")
```

## Cell 7 — Smoke test BOTH models (skips a model already smoked) → GATE 1

```python
import time, pandas as pd
def smoke_done(m): return os.path.exists(f"{PROJECT}/{m}_smoke/weights/best.pt")

for m in ("yolo11m", "rtdetr-l"):
    if smoke_done(m):
        print("smoke already done:", m); continue
    t = time.time()
    !cd {CODE} && python src/train_detector.py --model {m} --smoke \
        --batch {BATCH[m]} --root {ROOT} --data {BAL} --project {PROJECT} --work-dir /content
    print(f"{m} smoke wall time: {time.time()-t:.0f}s")

# Per-epoch timing -> how many full-data epochs fit in 3 hours (smoke uses 5% data)
for m in ("yolo11m", "rtdetr-l"):
    csv = f"{PROJECT}/{m}_smoke/results.csv"
    if not os.path.exists(csv):
        print(m, ": no smoke results"); continue
    df = pd.read_csv(csv); df.columns = [c.strip() for c in df.columns]
    if "time" in df.columns and len(df) >= 1:
        per_smoke = df["time"].iloc[-1] / len(df)      # sec/epoch on 5% of train
        per_full  = per_smoke / 0.05                   # ~sec/epoch on full train
        print(f"{m}: ~{per_full:.0f}s/epoch (full) -> <=3h allows ~{int(3*3600/per_full)} epochs")
```

**HUMAN GATE 1 — send me this cell's output** (both wall times and the
per-epoch estimates). I will pick a single `EPOCHS` value (same for both models,
each under 3 hours), you set it in Cell 1, then run the cells below.

## Cell 8 — Full train yolo11m (resumes if interrupted; skips if finished)

```python
def train_done(m):
    csv = f"{PROJECT}/{m}/results.csv"
    if not os.path.exists(csv): return False
    try:
        import pandas as pd; return len(pd.read_csv(csv)) >= EPOCHS
    except Exception: return False

m = "yolo11m"
if train_done(m):
    print("full train done:", f"{PROJECT}/{m}/weights/best.pt")
else:
    resume = "--resume" if os.path.isdir(f"{PROJECT}/{m}") else ""
    !cd {CODE} && python src/train_detector.py --model {m} --epochs {EPOCHS} \
        --batch {BATCH[m]} --root {ROOT} --data {BAL} --project {PROJECT} \
        --work-dir /content {resume}
```

## Cell 9 — Full train rtdetr-l (resumes if interrupted; skips if finished)

```python
m = "rtdetr-l"
if train_done(m):
    print("full train done:", f"{PROJECT}/{m}/weights/best.pt")
else:
    resume = "--resume" if os.path.isdir(f"{PROJECT}/{m}") else ""
    !cd {CODE} && python src/train_detector.py --model {m} --epochs {EPOCHS} \
        --batch {BATCH[m]} --root {ROOT} --data {BAL} --project {PROJECT} \
        --work-dir /content {resume}
```

## Cell 10 — Evaluate both on the test split (skips if JSON cached on Drive)

```python
# NOTE: the test split is empty until Stage 3 (your labelled local frames).
# Until then, add  --split val  to get numbers on the validation set instead.
for m in ("yolo11m", "rtdetr-l"):
    cached = f"{RES_DR}/eval_{m}.json"
    if os.path.exists(cached):
        print("eval cached:", m); continue
    !cd {CODE} && python src/evaluate.py --weights {PROJECT}/{m}/weights/best.pt \
        --data {DATA} --name {m} --arch {m} --work-dir /content
    src = f"{CODE}/results/eval_{m}.json"
    if os.path.exists(src): shutil.copy(src, cached); print("saved", cached)
```

## Cell 11 — Benchmark FPS both (skips if JSON cached on Drive)

```python
for m in ("yolo11m", "rtdetr-l"):
    cached = f"{RES_DR}/benchmark_{m}.json"
    if os.path.exists(cached):
        print("benchmark cached:", m); continue
    !cd {CODE} && python src/benchmark_fps.py --weights {PROJECT}/{m}/weights/best.pt \
        --data {DATA} --name {m} --arch {m} --work-dir /content
    src = f"{CODE}/results/benchmark_{m}.json"
    if os.path.exists(src): shutil.copy(src, cached); print("saved", cached)
```

## Cell 12 — Build the comparison (table + trade-off chart) → Drive

```python
# bring cached JSONs back so compare.py can read them
for m in ("yolo11m", "rtdetr-l"):
    for kind in ("eval", "benchmark"):
        c = f"{RES_DR}/{kind}_{m}.json"
        if os.path.exists(c): shutil.copy(c, f"{CODE}/results/{kind}_{m}.json")
!cd {CODE} && python src/compare.py --models yolo11m rtdetr-l
for f in ("comparison.csv", "comparison.md", "tradeoff_map_vs_fps.png"):
    s = f"{CODE}/results/{f}"
    if os.path.exists(s): shutil.copy(s, f"{RES_DR}/{f}")
print("comparison saved to", RES_DR)
```
