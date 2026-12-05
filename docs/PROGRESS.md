# Deliverable 1 — progress log

Rule: every number in a report comes from a saved `results/*.json` or `*.csv`
from a real run. If a run has not happened, it says **not run yet**.

_Last updated: 2026-12-06 (Stage 1 built)._

## Stage status

| Stage | What it is | State |
|-------|------------|-------|
| 1 | One resumable Colab runner | **Built — awaiting GATE 1 (your smoke run)** |
| 2 | Local footage tools (video_info, extract_frames, prelabel, prepare_local_split) | Not started |
| 3 | Rebuild dataset with your labelled frames | Not started |
| 4 | Tracking metrics (MOTA/IDF1/ID switches) | Not started |
| 5 | Pipeline + error analysis + demo video | Not started |
| 6 | Technical note + viva cheat sheet | Not started |

## Done

- **Stage 1 — resumable runner.** `notebooks/colab_run_all.md`: mount Drive →
  unzip `ppe5_data.zip` → clone → install → `fix_imbalance --factor 6` →
  smoke both models → full train yolo11m → full train rtdetr-l → evaluate →
  benchmark → compare. Each stage skips itself if its Drive output already
  exists; full-train cells auto-add `--resume` if a run dir exists but is
  unfinished. Training image count is printed and the run **stops if it equals
  6,479** (meaning rebalancing did not apply); expected ~8,589.
- **Training settings (train_detector.py).** AMP on by default, `imgsz 640`,
  `workers 2`, `patience 10`, `save_period 1` (checkpoint every epoch to the
  Drive `--project`), `seed 42`, `--cache` optional (default off). `--work-dir`
  removes every hardcoded `/kaggle/working`; `--project` can point at Drive.
- Hardware/library versions print at the start of every training run
  (`report_environment`).

## Results captured so far

- Class balance (full SH17-derived train): person 13,802 · helmet 927 ·
  no_helmet 11,234 · vest 530 · no_vest 11,815
  (`results/derived_label_counts.csv`, real build run).
- Pseudo-label compliant check: **0 / 50** sampled compliant images had a
  wrongly-derived `no_` box (your Kaggle run).
- Detector metrics (mAP, FPS, comparison): **not run yet.**
- Tracking metrics (MOTA/IDF1): **not run yet.**

## Next

- Stage 2 footage tools, after GATE 1 and GATE 2.

## What you must do by hand (current ask)

**GATE 1 — now:** On a Colab GPU runtime, run `notebooks/colab_run_all.md`
cells 1–7 and send me the **Cell 7 output** (both smoke wall times and the
per-epoch estimates). Prerequisite: `MyDrive/ppe5_data.zip` present (the repo is
public, so no GitHub token is needed). I will then pick a single `EPOCHS` value (same
for both models, each under 3 hours) for you to put in Cell 1 before the full
training cells.

## Upcoming human gates

- **GATE 2:** give the video split, import frames into CVAT, correct boxes,
  export YOLO labels to `data/local/labels`.
- **GATE 3:** rerun training + evaluation on Colab against the real test set.
- **GATE 4:** label person IDs on one test clip in CVAT, export MOT format.
- **GATE 5:** pick and confirm 5 failure cases.
