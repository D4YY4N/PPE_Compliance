# PPE Compliance Monitor: Setup Guide for Site Technicians

This guide installs and runs the PPE monitor on one Windows laptop. The monitor
watches a camera or video, flags workers without a helmet or safety vest inside
a danger zone, and shows alerts on a local web page. **No internet connection is
needed while it runs, and no video leaves the laptop.** Only alert records and
blurred snapshots are saved.

## 1. What you need

| Item | Minimum | Tested on |
|---|---|---|
| Laptop | 6-core x86 CPU, 8 GB RAM, Windows 10/11 | AMD Ryzen 5 4600H (6 cores / 12 threads), 7.4 GB usable RAM, no GPU |
| Free disk | 5 GB | |
| Python | 3.11, 3.12 or 3.13 (64-bit) | 3.14 also worked |
| Power | **Charger plugged in, Windows power mode "Best performance"** | On battery the speed drops by more than half |

## 2. Install (one time, about 15 minutes)

Open **PowerShell** and run these lines one by one:

```powershell
cd C:\PPE_Compliance                       # the folder with this project
py -m venv .venv                           # create a private Python environment
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-local.txt
```

Then copy the model files into `weights\` (they are not in the code repository):

| File / folder | What it is |
|---|---|
| `weights\optimized\yolo11m_final_50ep_int8_480_openvino_model\` | the deployed detector (8-bit, 480 px) |
| `weights\face_detection_yunet_2023mar.onnx` | face detector used for blurring (from the OpenCV model zoo) |

Check the install (should end with `OK`):

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests
```

## 3. Set the danger zone

A zone is a JSON file in `zones\`. Points are fractions of the image (0 = left/top,
1 = right/bottom), so the same file works for any camera resolution.
Example, `zones\lower_60pct.json` (ground level of the view):

```json
{"name": "Ground level", "polygon": [[0.0, 0.4], [1.0, 0.4], [1.0, 1.0], [0.0, 1.0]]}
```

To make your own, pause the camera view, note the corners of the danger area as
fractions of the width and height, and save them the same way.

## 4. Run the dashboard (normal use)

```powershell
cd C:\PPE_Compliance
.venv\Scripts\streamlit.exe run src\dashboard.py
```

A browser page opens at **http://localhost:8501**. It is only reachable from this laptop.

1. In the left panel choose the **Model** (`..._int8_480_openvino_model`), the **Camera / video**, and the **Danger zone**.
2. Leave **Process every N-th frame = 3** for a 25–30 fps camera (gives 8–10 processed frames per second).
3. Click **Start**. Faces are blurred on screen automatically.
4. Each alert shows time, zone, track ID and type, with a blurred snapshot.
5. After checking a snapshot, tick **false_alarm** if the alert was wrong. The page shows **false alarms per hour**.
6. **New session** clears the list. Old sessions stay in `results\dashboard\<date_time>\`.

## 5. Run from the command line (no browser)

```powershell
.venv\Scripts\python.exe src\run_pipeline.py C:\path\to\video.mp4 `
    --weights weights\optimized\yolo11m_final_50ep_int8_480_openvino_model --imgsz 480 `
    --enhance auto --zone zones\lower_60pct.json --output ""
```

Writes `results\alerts.csv`, blurred snapshots in `results\alert_snapshots\`, and
the speed of each step in `results\pipeline_timing.json`.
`--output ""` means no video is saved (keep it like that on site).

## 6. Data kept and how long

| Stored | Where | Keep for |
|---|---|---|
| Alert records (time, camera, zone, track ID, type) | `results\dashboard\<session>\alerts.csv` | 30 days |
| Blurred snapshot per alert | `results\dashboard\<session>\snapshots\` | 30 days |
| Raw video | **never stored** | – |

Delete sessions older than 30 days, for example every Monday:

```powershell
Get-ChildItem results\dashboard -Directory | Where-Object { $_.CreationTime -lt (Get-Date).AddDays(-30) } | Remove-Item -Recurse
```

## 7. Problems and fixes

| Problem | Fix |
|---|---|
| Speed below 8 fps | Plug in the charger, set power mode to Best performance, close other programs. |
| `face model not found` | Copy `face_detection_yunet_2023mar.onnx` into `weights\`. |
| `is not a supported model format` | The OpenVINO folder name must end in `_openvino_model`. |
| Page does not open | Use the address printed in PowerShell (`http://localhost:8501`). |
| Many alerts on people far away | Draw a tighter danger zone; distant workers are detected less reliably. |
| Dark or grainy camera | Keep `--enhance auto` (it removes noise only when a frame is grainy). |

## 8. Known limits

- Tested on short phone videos (2 minutes in total). Accuracy on a new site must be checked before relying on it.
- Detection of vests and of distant workers is weaker than detection of missing helmets.
- The blur covers faces the detector finds plus a face band on every person in stored snapshots. A face of a person the model did not detect at all is not blurred.
