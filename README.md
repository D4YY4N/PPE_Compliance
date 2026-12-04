# PPE Compliance — Real-Time Vision-Based Monitoring

A computer-vision system that flags construction-site workers who are missing a
**helmet** or a **safety vest**, in real time, from CCTV or phone footage. It
detects each person, decides whether they are wearing the required PPE, tracks
them across frames so one violation raises one alert, and only alerts when a
violation lasts longer than a set time inside a marked danger zone.

This repository covers **Deliverable 1** of the AIC-304 (Computer Vision) course
project: the detection → tracking → association → violation pipeline, plus the
dataset-preparation tooling.

## Classes

`person`, `helmet`, `no_helmet`, `vest`, `no_vest`

## Folder structure

```
PPE_Compliance/
├── src/                     # all source code
│   ├── inspect_sh17.py      # inspect the SH17 dataset (classes, counts, samples)
│   ├── extract_frames.py    # sample + dedup frames from local videos
│   ├── associate.py         # assign PPE boxes to people (one frame)
│   ├── violation.py         # danger-zone + smoothing + one-alert-per-violation
│   └── run_pipeline.py      # YOLO(person) + ByteTrack -> associate -> violation
├── tests/                   # unit tests (associate, violation)
├── notebooks/               # Kaggle setup / run instructions
├── data/                    # datasets (git-ignored; keep locally)
├── results/                 # outputs: numbers, CSVs, videos (git-ignored)
├── docs/                    # project brief (CCP.docx)
├── requirements.txt         # core deps — KAGGLE-SAFE (no torch)
└── requirements-local.txt   # core deps + pinned torch/torchvision (Windows)
```

## Local setup (Windows)

```powershell
# 1. Create and activate a virtual environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies (includes a CPU build of torch)
pip install -r requirements-local.txt
```

Run the tests:

```powershell
python -m unittest discover -s tests -v
```

Run the pipeline with no model/video (wiring demo):

```powershell
python src\run_pipeline.py --synthetic-demo
```

Run the pipeline on a real video (downloads yolov8n.pt on first use):

```powershell
python src\run_pipeline.py "C:\path\to\clip.mp4"
```

## Running on Kaggle (GPU)

Kaggle provides its own GPU-enabled PyTorch, so **do not install torch there**.
Use the Kaggle-safe `requirements.txt` only. Step-by-step notebook cells and the
GitHub-token checklist are in [`notebooks/kaggle_setup.md`](notebooks/kaggle_setup.md).

In short:
1. Clone this private repo using a GitHub token stored in **Kaggle Secrets**.
2. `pip install -r requirements.txt` (no torch changes).
3. Attach the SH17 dataset under `/kaggle/input/`.
4. Run `src/inspect_sh17.py` and zip `results/` to download.

## Results

_Placeholder — to be filled in after the dataset and detector runs:_

- **Dataset summary:** class list, per-split image counts, per-class instance
  counts, class-balance notes. _(from `inspect_sh17.py`)_
- **Detector comparison:** mAP@0.5, mAP@0.5:0.95, per-class recall, FPS for the
  two detectors. _(later task)_
- **Tracking:** MOTA, IDF1, ID switches on a labelled clip. _(later task)_
- **Error analysis:** failure cases by cause with proposed fixes. _(later task)_
