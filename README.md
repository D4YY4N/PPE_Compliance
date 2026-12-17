# PPE Compliance Monitor

Real-time detection of construction workers **without a helmet or safety vest**,
running on an ordinary laptop CPU. The system detects every person, decides whether
each wears a helmet and a vest, tracks workers across frames, and raises **one alert**
when a violation lasts more than **3 s inside a danger zone**. Faces are blurred,
nothing leaves the laptop, and alerts appear on a local dashboard.

*AIC-304 Computer Vision, Bahria University · Muhammad Dayyan Munir, Ayesha Javed*

## Quick start (Windows PowerShell)

```powershell
# run these in PowerShell from the PPE_Compliance folder
py -m venv .venv                                  # first time only
.\.venv\Scripts\Activate.ps1                       # every new PowerShell window
pip install -r requirements-local.txt             # first time only

python -m unittest discover -s tests              # 31 tests
streamlit run src\dashboard.py                    # dashboard, opens http://localhost:8501
python src\run_pipeline.py data\local\Videos\NO_H_NO_V.mp4 --enhance auto --output ""
```

The model files are not in this repository (see *Files not in Git*). A technician's
step-by-step guide is in [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md).

```
video -> [denoise if grainy] -> YOLO11m INT8 (OpenVINO) -> ByteTrack (person IDs)
      -> helmet/vest-to-person matching -> zone + 3 s rule -> face blur
      -> dashboard + alert CSV + blurred snapshot
```

Classes: `person` · `helmet` · `no_helmet` · `vest` · `no_vest`

## Results (all from our own runs, seed 42)

**Deliverable 1: detector comparison** (fine-tuned on SH17 + our own frames; scored with
`src/evaluate.py`, conf 0.25, IoU 0.5)

| | YOLO11m (49 epochs) | RT-DETR-L (50 epochs) |
|---|---|---|
| SH17 test, 648 images: mAP50 / mAP50-95 | 0.639 / 0.468 | **0.680 / 0.485** |
| Our site frames, 97 images: mAP50 / mAP50-95 | 0.497 / 0.318 | **0.590 / 0.357** |
| Recall SH17: person / no_helmet | 0.888 / 0.900 | 0.896 / 0.910 |
| Speed, T4 GPU, end to end | **52.8 fps** (Colab) | 15.1 fps (Kaggle) |
| Speed, laptop CPU, full pipeline at 1080p | **2.8 fps** | 1.2 fps |

YOLO11m was chosen: RT-DETR is more accurate, but about 2.3x slower on the deployment CPU
and 3.5x slower on the GPU; at 1.2 fps it would need about an 8x speed-up to reach 10 fps.

**Acceptance check** (brief: person recall ≥ 0.90, no_helmet ≥ 0.85). At the thresholds
the pipeline uses (person boxes from conf 0.10, helmet/vest from 0.30; `src/operating_point.py`),
the deployed INT8 model reaches **person 0.900 and no_helmet 0.873 on the SH17 test set**.
On our own 97 site frames it does not: person 0.864, no_helmet 0.411 (distant and
partly hidden workers; see the error analysis).

**Tracking** (ByteTrack, one labelled clip, 274 frames, 5 workers): 1 ID switch. MOTA / IDF1
are 0.02 / 0.49 at IoU 0.5 and 0.70 / 0.78 at IoU 0.3, because the hand-drawn tracking
boxes are loose.

**Deliverable 2: deployment on a laptop CPU** (AMD Ryzen 5 4600H, 6 cores, no GPU;
1080p video, faces blurred, every frame drawn)

| Model | Detect | End to end | Peak RAM | no_helmet recall (SH17) |
|---|---|---|---|---|
| YOLO11m PyTorch, 640 px | 350 ms | 2.8 fps | 734 MB | 0.900 |
| OpenVINO FP32, 640 px | 357 ms | 2.8 fps | 786 MB | 0.900 |
| OpenVINO INT8, 640 px | 133 ms | 7.2 fps | 652 MB | 0.899 |
| **OpenVINO INT8, 480 px (deployed)** | **78 ms** | **11.8 fps** | **639 MB** | **0.875 (-2.5 pts)** |
| OpenVINO INT8, 416 px | 61 ms | 14.7 fps | 635 MB | 0.863 (-3.7 pts) |

Other stages per frame: decode 8.7 ms (in a parallel thread), track 0.6 ms, alert logic
< 0.1 ms, face blur 5 ms. CPU use 44%.

**Robustness** (INT8 480, SH17 test mAP50): clean 0.621 · low light 0.552 · motion blur
0.471 · **noise 0.449 → 0.571 with auto-denoise** (the fix for the weakest condition).

**Alerts on our 11 site videos (120.6 s):** 12 alerts, 0 false alarms.

**Scaling (bonus)**, separate pipeline copies on one laptop, 1080p: 1 stream 12.2 fps ·
2 streams 5.5 fps each (1.3 GB) · 4 streams 3.0 fps each (2.6 GB). The laptop processes
about 11–13 frames per second in total: **one camera at 10 fps**, or four at about 3 fps.

Full numbers: `results/` (JSON/CSV per experiment).

## Repository

| Folder / file | What it is |
|---|---|
| `src/` | all code (table below) |
| `tests/` | unit tests for matching, alert logic and dataset building |
| `notebooks/ppe_final_training.ipynb` | Colab: build the dataset, train YOLO11m and RT-DETR, score both |
| `notebooks/ppe_kaggle_rtdetr.ipynb` | Kaggle: resume RT-DETR training safely across sessions |
| `zones/` | danger-zone files (points as fractions of the frame) |
| `docs/` | brief (`CCP.docx`), setup guide, ethics and privacy note |
| `.streamlit/` | dashboard theme; server bound to localhost |
| `data/local/exclude_frames.txt`, `split.json` | which own frames were excluded / which videos are test |

**Code in `src/`**

| Stage | Script | Purpose |
|---|---|---|
| Data | `inspect_sh17.py` | look at the SH17 dataset (classes, counts, samples) |
| | `build_dataset.py` | SH17 17 classes → our 5 classes (derives no_helmet / no_vest) |
| | `check_pseudolabels.py` | draw derived labels to check them by eye |
| | `extract_frames.py`, `video_info.py` | sample frames from our own videos |
| | `prelabel.py`, `build_cvat_zips.py` | draft labels and CVAT upload files for hand correction |
| | `finalize_dataset.py` | merge SH17 + our labelled frames into the final dataset |
| | `class_balance.py`, `fix_imbalance.py` | measure class balance; oversample rare classes (x6) |
| Train / score | `train_detector.py` | fine-tune YOLO11m or RT-DETR-L (resumable) |
| | `evaluate.py`, `benchmark_fps.py`, `compare.py` | mAP and recall, speed, comparison table |
| | `operating_point.py` | recall/precision at the pipeline's own thresholds |
| | `track_eval.py` | MOTA, IDF1, ID switches on the labelled clip |
| | `failure_cases.py` | worst test images, drawn for error analysis |
| Pipeline | `ppe_core.py` | the per-frame pipeline (shared by CLI and dashboard) |
| | `associate.py` | give each helmet/vest box to one person (containment rule) |
| | `violation.py` | danger zone, 5-frame smoothing, 3 s rule, one alert per event |
| | `run_pipeline.py` | run a video end to end; per-stage timing, memory, CPU use |
| | `dashboard.py` | local Streamlit dashboard |
| Deployment | `export_optimized.py` | export to OpenVINO FP32 / INT8 at chosen sizes |
| | `robustness.py` | low light / motion blur / noise test and fixes |
| | `scaling_test.py` | 1, 2 and 4 streams on one laptop |
| | `make_demo.py` | join annotated clips into the demo video |

## Files not in Git

Kept out of the public repository on purpose (privacy and size): site videos and frames,
labels, datasets, model weights, results. Shared separately with the submission:

- `weights/yolo11m_final_50ep.pt`, `weights/rtdetr_final_50ep.pt` (trained models)
- `weights/optimized/yolo11m_final_50ep_int8_480_openvino_model/` (deployed model)
- `weights/face_detection_yunet_2023mar.onnx` (OpenCV model zoo, for face blur)
- `data/local/labels/` and `data/local/frames/` (our labelled frames)

## Hardware and reproducibility

Training: Google Colab and Kaggle, NVIDIA T4. Deployment and all CPU numbers: ASUS
Vivobook, AMD Ryzen 5 4600H (6 cores / 12 threads), 7.4 GB RAM, Windows 11, Python 3.14,
OpenVINO 2026.5, on mains power. Seed 42 everywhere. Package versions are pinned in
`requirements.txt` (Colab/Kaggle) and `requirements-local.txt` (laptop).
