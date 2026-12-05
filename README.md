<h1 align="center">🦺 PPE Compliance</h1>

<p align="center">
  <b>Real-time vision that catches a missing hard hat or hi-vis vest — before it becomes an incident.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%20%E2%80%93%203.13-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/YOLO-Ultralytics-00BFA5?logo=yolo&logoColor=white" alt="Ultralytics">
  <img src="https://img.shields.io/badge/tracker-ByteTrack-6f42c1" alt="ByteTrack">
  <img src="https://img.shields.io/badge/tests-29%20passing-brightgreen" alt="Tests">
  <img src="https://img.shields.io/badge/status-Deliverable%201%20in%20progress-orange" alt="Status">
</p>

---

A construction site has dozens of cameras and one safety officer who can't watch
them all. This system watches for them: it **detects every worker**, decides
whether each one is **wearing a helmet and a vest**, **tracks** them across
frames so one violation raises **one** alert (not one per frame), and only sounds
the alarm when a violation **persists** inside a marked **danger zone**.

Built for **AIC-304 (Computer Vision)** — this repo is **Deliverable 1**: the
dataset pipeline and the full detection → tracking → association → violation
logic.

```
 video ─▶ YOLO (person) ─▶ ByteTrack (IDs) ─▶ associate PPE ─▶ violation logic ─▶ alerts.csv + annotated video
```

## ✨ Highlights

- **Builds its own labels.** SH17 has no "no helmet / no vest" classes, so the
  builder **derives** them from geometry — and ships a tool to let you *verify*
  those pseudo-labels by eye.
- **Runs end-to-end today**, before any model is trained — a `--synthetic-demo`
  mode drives the whole pipeline with zero setup.
- **Kaggle-ready.** Clone-with-a-secret, GPU-safe requirements, copy-paste cells.
- **Tested.** 29 unit tests cover the association, violation, and label-derivation
  geometry.

## 🎯 Classes

`person` · `helmet` · `no_helmet` · `vest` · `no_vest`

## 🗂️ What's inside

| File | What it does |
|---|---|
| `src/inspect_sh17.py` | Inspect SH17 — class list, per-split & per-class counts, 20 annotated samples |
| `src/build_dataset.py` | Convert SH17 (17 cls) → a clean **5-class** YOLO dataset, deriving the negatives |
| `src/check_pseudolabels.py` | Draw the derived `no_helmet`/`no_vest` boxes so you can verify them |
| `src/extract_frames.py` | Sample + de-duplicate frames from your own site videos |
| `src/associate.py` | Assign each PPE box to the right person in a frame |
| `src/violation.py` | Danger-zone test + flicker smoothing + one-alert-per-violation |
| `src/run_pipeline.py` | YOLO(person) + ByteTrack → associate → violation → video + CSV |
| `notebooks/kaggle_setup.md` | Exact Kaggle cells + GitHub-token checklist |

## 🧪 How the dataset is built

SH17 is a general human/PPE dataset — it has `person`, `helmet`, `head`,
`safety-vest`, but **no negatives**. `build_dataset.py` derives them:

- `person` / `helmet` / `safety-vest` → **person** / **helmet** / **vest** (direct)
- **no_helmet** ← a `head` not covered by a `helmet` (containment threshold)
- **no_vest** ← the upper torso of a `person` with no overlapping vest
  (skipped for people too small for a vest to be visible)

Images are copied and resized (longest side ≤ 1280 px, JPEG q90) into a
**self-contained** dataset, so training never sees SH17's original 17-class
labels. Your own labelled frames become the **test** split, untouched. Because
the negatives are pseudo-labels, `check_pseudolabels.py` lets you spot-check a
sample and mark each one correct or wrong.

## 🚀 Quick start (Windows)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-local.txt      # includes a CPU build of torch

python -m unittest discover -s tests -v     # 29 tests
python src\run_pipeline.py --synthetic-demo # see the whole pipeline run, no model needed
```

Run on a real clip (downloads `yolov8n.pt` on first use):

```powershell
python src\run_pipeline.py "C:\path\to\clip.mp4"
```

## ☁️ Running on Kaggle (GPU)

Kaggle ships its own GPU PyTorch, so **don't install torch there** — use the
Kaggle-safe `requirements.txt`. Full copy-paste cells and the token checklist
live in [`notebooks/kaggle_setup.md`](notebooks/kaggle_setup.md).

1. Clone this private repo with a GitHub token from **Kaggle Secrets**
2. `pip install -r requirements.txt` _(no torch changes)_
3. Attach the **SH17** dataset under `/kaggle/input/`
4. `inspect_sh17.py` → `build_dataset.py` → `check_pseudolabels.py` → zip `results/`

## 📦 Project layout

```
PPE_Compliance/
├── src/            # all source code (see table above)
├── tests/          # unit tests — 29 passing
├── notebooks/      # Kaggle setup / run cells
├── data/           # datasets (git-ignored; data/sh17_names.txt is tracked)
├── results/        # outputs: numbers, CSVs, videos (git-ignored)
├── docs/           # project brief (CCP.docx)
├── requirements.txt         # KAGGLE-SAFE core deps (no torch)
└── requirements-local.txt   # core deps + pinned torch/torchvision (Windows)
```

## 🧭 Status & roadmap

- [x] Dataset inspection (`inspect_sh17.py`)
- [x] 5-class dataset builder + pseudo-label verification
- [x] Model-independent pipeline: associate · violation · run_pipeline (29 tests)
- [ ] Train & compare detectors (YOLO vs. RT-DETR) on the 5-class set
- [ ] Swap trained weights into `run_pipeline.py --weights`
- [ ] Tracking metrics (MOTA / IDF1 / ID switches) + error analysis

## 📊 Results

_Filled in after the dataset and detector runs:_

| Area | Metrics | Source |
|---|---|---|
| Dataset | class list, per-split & per-class counts, balance notes | `inspect_sh17.py` / `build_dataset.py` |
| Detector | mAP@0.5, mAP@0.5:0.95, per-class recall, FPS | _later_ |
| Tracking | MOTA, IDF1, ID switches | _later_ |
| Errors | ≥5 failure cases by cause + fixes | _later_ |

---

<p align="center"><sub>AIC-304 Computer Vision · Deliverable 1 · built with Python + Ultralytics</sub></p>
