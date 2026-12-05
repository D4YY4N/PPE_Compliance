# PPE Compliance — Real-Time Vision-Based Monitoring

A computer-vision system that flags construction-site workers who are missing a
**helmet** or a **safety vest**, in real time, from CCTV or phone footage. It
detects each person, decides whether they are wearing the required PPE, tracks
them across frames so one violation raises one alert, and only alerts when a
violation lasts longer than a set time inside a marked danger zone.

This repository covers **Deliverable 1** of the AIC-304 (Computer Vision) course
project: dataset preparation plus the detection → tracking → association →
violation pipeline.

## Classes

`person`, `helmet`, `no_helmet`, `vest`, `no_vest`

## Folder structure

```
PPE_Compliance/
├── src/
│   ├── inspect_sh17.py        # inspect SH17 (classes, counts, annotated samples)
│   ├── build_dataset.py       # SH17 (17 cls) -> 5-class YOLO dataset (derives negatives)
│   ├── check_pseudolabels.py  # draw derived no_helmet/no_vest boxes to verify them
│   ├── extract_frames.py      # sample + dedup frames from local videos
│   ├── associate.py           # assign PPE boxes to each person (one frame)
│   ├── violation.py           # danger-zone + smoothing + one-alert-per-violation
│   └── run_pipeline.py        # YOLO(person) + ByteTrack -> associate -> violation
├── tests/                     # unit tests (associate, violation, build_dataset) — 29 tests
├── notebooks/kaggle_setup.md  # exact Kaggle notebook cells + token checklist
├── data/                      # datasets (git-ignored); data/sh17_names.txt is tracked
├── results/                   # outputs: numbers, CSVs, videos (git-ignored)
├── docs/                      # project brief (CCP.docx)
├── requirements.txt           # core deps — KAGGLE-SAFE (no torch)
└── requirements-local.txt     # core deps + pinned torch/torchvision (Windows)
```

## How the dataset is built

SH17 has 17 classes but **no `no_helmet` / `no_vest`**, so `build_dataset.py`
derives them from geometry:

- `person`, `helmet`, `safety-vest` → **person**, **helmet**, **vest** (direct).
- **no_helmet** = a `head` box not covered by a `helmet` (containment threshold).
- **no_vest** = the upper torso of a `person` with no overlapping `safety-vest`
  (skipped for people too small for a vest to be visible).

Images are copied and resized (longest side ≤ 1280, JPEG q90) into a
self-contained dataset so training never sees SH17's original labels. Your own
labelled local frames form the **test** split with their real labels unchanged.
The derived negatives are pseudo-labels — verify them with `check_pseudolabels.py`.

## Local setup (Windows)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-local.txt      # includes a CPU build of torch
```

Run the tests (29):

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

Kaggle provides its own GPU-enabled PyTorch, so **do not install torch there** —
use the Kaggle-safe `requirements.txt` only. Full copy-paste notebook cells and
the GitHub-token checklist are in
[`notebooks/kaggle_setup.md`](notebooks/kaggle_setup.md).

In short:
1. Clone this private repo with a GitHub token from **Kaggle Secrets**.
2. `pip install -r requirements.txt` (no torch changes).
3. Attach the SH17 dataset under `/kaggle/input/`.
4. `python src/inspect_sh17.py <sh17-path>` — inspect classes/counts.
5. `python src/build_dataset.py <sh17-path> --out /kaggle/working/ppe5` — build the 5-class set.
6. `python src/check_pseudolabels.py --out /kaggle/working/ppe5` — verify derived boxes.
7. Zip `results/` to download.

## Status

Done: dataset inspection, 5-class dataset builder + pseudo-label check, and the
full (model-independent) pipeline logic with 29 passing unit tests.

Next: train/compare detectors on the 5-class set, then swap trained weights into
`run_pipeline.py --weights`.

## Results

_Placeholder — filled in after the dataset and detector runs:_

- **Dataset summary:** class list, per-split image counts, per-class instance
  counts, class-balance notes. _(from `inspect_sh17.py` / `build_dataset.py`)_
- **Detector comparison:** mAP@0.5, mAP@0.5:0.95, per-class recall, FPS for two
  detectors. _(later task)_
- **Tracking:** MOTA, IDF1, ID switches on a labelled clip. _(later task)_
- **Error analysis:** ≥5 failure cases by cause with proposed fixes. _(later task)_
