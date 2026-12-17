# PPE Compliance Monitor

![Python](https://img.shields.io/badge/Python-3.11%E2%80%933.14-3776AB?logo=python&logoColor=white)
![Detector](https://img.shields.io/badge/detector-YOLO11m-1F4E79)
![OpenVINO](https://img.shields.io/badge/OpenVINO-INT8-0071C5)
![Speed](https://img.shields.io/badge/laptop%20CPU-11.8%20fps%20%40%201080p-2E7D32)
![Tracker](https://img.shields.io/badge/tracker-ByteTrack-555555)
![Dashboard](https://img.shields.io/badge/dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-31%20passing-2E7D32)

Real-time detection of construction workers **without a helmet or safety vest**, running on
an ordinary laptop CPU. The system finds every person, decides whether each one wears a
helmet and a vest, follows workers across frames, and raises **one alert** when a violation
lasts more than **3 seconds inside a danger zone**. Faces are blurred, no video leaves the
laptop, and alerts appear on a local dashboard.

*AIC-304 Computer Vision, Bahria University · Muhammad Dayyan Munir, Ayesha Javed*

**Contents:** [At a glance](#at-a-glance) · [How it works](#how-it-works) ·
[Quick start](#quick-start-windows-powershell) · [Results](#results) ·
[Limitations](#limitations) · [Repository](#repository) · [Files not in Git](#files-not-in-git) ·
[Hardware](#hardware-and-reproducibility)

---

## At a glance

| | |
|---|---|
| **Classes** | `person` · `helmet` · `no_helmet` · `vest` · `no_vest` |
| **Data** | SH17 public dataset (5,831 training images) + 218 frames from our own site videos, labelled by hand in CVAT |
| **Chosen model** | YOLO11m, quantised to INT8 with OpenVINO, 480 px input |
| **Speed** | **11.8 fps** end to end on 1080p video, laptop CPU (Ryzen 5 4600H), 639 MB memory |
| **Accuracy (SH17 test)** | person recall **0.900**, no_helmet recall **0.873** (targets 0.90 / 0.85) |
| **Accuracy (our site frames)** | person recall 0.864, no_helmet recall 0.411 (the main open problem) |
| **Alerts on our 11 videos** | 12 alerts, 0 false alarms in 2 minutes of video |
| **Privacy** | faces pixelated on screen and in every saved snapshot; records kept 30 days |

## How it works

```mermaid
flowchart LR
    A[1080p video frame] --> B{Grainy?}
    B -- yes --> C[Denoise]
    B -- no --> D
    C --> D[YOLO11m INT8<br/>person, helmet, vest]
    D --> E[ByteTrack<br/>one ID per worker]
    E --> F[Match helmet/vest<br/>to each worker]
    F --> G[Danger zone +<br/>5-frame vote + 3 s rule]
    G --> H[Face blur]
    H --> I[Dashboard]
    H --> J[Alert CSV +<br/>blurred snapshot]
```

Each alert records the time, camera, zone, track ID and violation type. The same worker can
only raise the same alert again after being compliant for 2 seconds.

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

The model files are not in this repository (see [Files not in Git](#files-not-in-git)).
A technician's step-by-step guide is in [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md), and the
privacy and ethics note is in [docs/ETHICS_NOTE.md](docs/ETHICS_NOTE.md).

## Results

All numbers come from our own runs with seed 42. Raw results are in `results/` (one JSON or
CSV file per experiment). Click a section to open it.

<details>
<summary><b>Detector comparison: YOLO11m against RT-DETR-L</b> (Deliverable 1)</summary>

<br>

Both fine-tuned on the same data with the same settings; scored with `src/evaluate.py`
(confidence 0.25, IoU 0.5).

| | YOLO11m (49 epochs) | RT-DETR-L (50 epochs) |
|---|---|---|
| SH17 test, 648 images: mAP50 / mAP50-95 | 0.639 / 0.468 | **0.680 / 0.485** |
| Our site frames, 97 images: mAP50 / mAP50-95 | 0.497 / 0.318 | **0.590 / 0.357** |
| Recall SH17: person / no_helmet | 0.888 / 0.900 | 0.896 / 0.910 |
| Speed, T4 GPU, end to end | **52.8 fps** (Colab) | 15.1 fps (Kaggle) |
| Speed, laptop CPU, full pipeline at 1080p | **2.8 fps** | 1.2 fps |

YOLO11m was chosen. RT-DETR-L is more accurate, but about 2.3 times slower on the laptop CPU
and 3.5 times slower on the GPU; at 1.2 fps it would need an 8 times speed-up to reach 10 fps.

</details>

<details>
<summary><b>Acceptance check: person and no_helmet recall</b></summary>

<br>

The brief asks for person recall of at least 0.90 and no_helmet recall of at least 0.85. At
the thresholds the pipeline actually uses (person boxes from confidence 0.10, helmet and vest
from 0.30; `src/operating_point.py`):

| Test set | Person recall | no_helmet recall | Met? |
|---|---|---|---|
| SH17 test (648 images) | **0.900** | **0.873** | Yes |
| Our site frames (97 images) | 0.864 | 0.411 | No |

On our own footage the model misses many distant and partly hidden heads (see the error
analysis in the report).

</details>

<details>
<summary><b>Tracking: MOTA, IDF1 and ID switches</b></summary>

<br>

ByteTrack on one hand-labelled clip (274 frames, 5 workers), deployed model:

| Matching threshold | MOTA | IDF1 | ID switches |
|---|---|---|---|
| IoU 0.5 | 0.02 | 0.49 | 1 |
| IoU 0.3 | 0.70 | 0.78 | 1 |

The scores at IoU 0.5 are low mainly because the hand-drawn reference boxes are looser than
the detector's boxes; IoU 0.3 matches what we see in the video.

</details>

<details>
<summary><b>Laptop deployment: speed against accuracy</b> (Deliverable 2)</summary>

<br>

AMD Ryzen 5 4600H, 6 cores, no GPU; 1080p video, faces blurred, every frame drawn.

| Model | Detect | End to end | Peak RAM | no_helmet recall (SH17) |
|---|---|---|---|---|
| YOLO11m PyTorch, 640 px | 350 ms | 2.8 fps | 734 MB | 0.900 |
| OpenVINO FP32, 640 px | 357 ms | 2.8 fps | 786 MB | 0.900 |
| OpenVINO INT8, 640 px | 133 ms | 7.2 fps | 652 MB | 0.899 |
| **OpenVINO INT8, 480 px (deployed)** | **78 ms** | **11.8 fps** | **639 MB** | **0.875 (-2.5 points)** |
| OpenVINO INT8, 416 px | 61 ms | 14.7 fps | 635 MB | 0.863 (-3.7 points) |

Time per frame for the other stages: decode 8.7 ms (in its own thread), tracking 0.6 ms,
alert logic under 0.1 ms, face blur 5 ms. CPU use 44%. On battery power the speed roughly
halves, so run it plugged in.

</details>

<details>
<summary><b>Robustness: low light, motion blur and noise</b></summary>

<br>

Deployed model, SH17 test set, conditions created in code from the test images:

| Condition | mAP50 | no_helmet recall |
|---|---|---|
| Clean | 0.621 | 0.873 |
| Low light | 0.552 | 0.828 |
| Motion blur | 0.471 | 0.743 |
| Noise (weakest) | 0.449 | 0.708 |
| **Noise + automatic denoising (our fix)** | **0.571** | **0.849** |

Auto mode only denoises frames that are actually noisy, so clean video is unchanged.
Brightening dark frames and sharpening blurred frames were also tried and did not help.

</details>

<details>
<summary><b>Alerts and scaling</b></summary>

<br>

**Alerts on our 11 site videos (120.6 s):** 12 alerts, all real violations, 0 false alarms.
Two minutes is too short to prove the target of fewer than 2 false alarms per hour, and the
labels show violations in 9 of the 11 clips while alerts came from 3, so many violations are
still missed.

**Scaling (bonus):** separate pipeline copies on one laptop, 1080p video.

| Streams | fps per stream | Total fps | Memory |
|---|---|---|---|
| 1 | 12.2 | 12.2 | 640 MB |
| 2 | 5.5 | 10.9 | 1.3 GB |
| 4 | 2.9 to 3.8 | 12.7 | 2.6 GB |

The laptop handles about 11 to 13 frames per second in total: one camera at 10 fps, or four
cameras at about 3 fps each.

</details>

## Limitations

- Accuracy on real site footage is the main gap: no_helmet recall is 0.41 on our frames.
- The test material is small (97 frames, 2 minutes of video), so the false-alarm rate per
  hour is not established.
- Speed was measured on an upscaled phone clip, not on CCTV mounted 4 to 8 m high.
- Fairness across skin tones was not measured.

## Repository

| Folder / file | What it is |
|---|---|
| `src/` | all code (see the table below) |
| `tests/` | unit tests for matching, alert logic and dataset building |
| `notebooks/ppe_final_training.ipynb` | Colab: build the dataset, train YOLO11m and RT-DETR, score both |
| `notebooks/ppe_kaggle_rtdetr.ipynb` | Kaggle: resume RT-DETR training safely across sessions |
| `zones/` | danger-zone files (points as fractions of the frame) |
| `docs/` | project brief (`CCP.docx`), setup guide, ethics and privacy note |
| `.streamlit/` | dashboard theme; server bound to localhost |
| `data/local/exclude_frames.txt`, `split.json` | which own frames were excluded and which videos are test |

<details>
<summary><b>What each script in <code>src/</code> does</b></summary>

<br>

| Stage | Script | Purpose |
|---|---|---|
| Data | `inspect_sh17.py` | look at the SH17 dataset (classes, counts, samples) |
| | `build_dataset.py` | SH17 17 classes to our 5 classes (derives no_helmet and no_vest) |
| | `check_pseudolabels.py` | draw derived labels to check them by eye |
| | `extract_frames.py`, `video_info.py` | sample frames from our own videos |
| | `prelabel.py`, `build_cvat_zips.py` | draft labels and CVAT upload files for hand correction |
| | `finalize_dataset.py` | merge SH17 and our labelled frames into the final dataset |
| | `class_balance.py`, `fix_imbalance.py` | measure class balance; oversample rare classes (x6) |
| Train and score | `train_detector.py` | fine-tune YOLO11m or RT-DETR-L (resumable) |
| | `evaluate.py`, `benchmark_fps.py`, `compare.py` | mAP and recall, speed, comparison table |
| | `operating_point.py` | recall and precision at the pipeline's own thresholds |
| | `track_eval.py` | MOTA, IDF1 and ID switches on the labelled clip |
| | `failure_cases.py` | worst test images, drawn for error analysis |
| Pipeline | `ppe_core.py` | the per-frame pipeline (shared by the command line and the dashboard) |
| | `associate.py` | give each helmet or vest box to one person (containment rule) |
| | `violation.py` | danger zone, 5-frame smoothing, 3 s rule, one alert per event |
| | `run_pipeline.py` | run a video end to end; time per stage, memory, CPU use |
| | `dashboard.py` | local Streamlit dashboard |
| Deployment | `export_optimized.py` | export to OpenVINO FP32 or INT8 at chosen sizes |
| | `robustness.py` | low light, motion blur and noise test, and fixes |
| | `scaling_test.py` | 1, 2 and 4 streams on one laptop |
| | `make_demo.py` | join annotated clips into the demo video |

</details>

## Files not in Git

Kept out of this public repository on purpose (privacy and size): site videos and frames,
labels, datasets, model weights and full results. They are supplied separately with the
submission:

- `weights/optimized/yolo11m_final_50ep_int8_480_openvino_model/` (deployed model)
- `weights/face_detection_yunet_2023mar.onnx` (OpenCV model zoo, used for face blurring)
- `weights/yolo11m_final_50ep.pt`, `weights/rtdetr_final_50ep.pt` (trained models)
- `data/local/labels/` and `data/local/frames/` (our labelled frames)

## Hardware and reproducibility

Training: Google Colab and Kaggle, NVIDIA T4. Deployment and all CPU numbers: ASUS Vivobook,
AMD Ryzen 5 4600H (6 cores, 12 threads), 7.4 GB RAM, Windows 11, Python 3.14, OpenVINO
2026.5, on mains power. Seed 42 everywhere. Package versions are pinned in
`requirements.txt` (Colab and Kaggle) and `requirements-local.txt` (laptop).
