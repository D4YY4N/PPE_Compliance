# Tidy plan (Phase 1 — for your OK before anything changes)

Branch: `tidy`. Baseline captured in `docs/tidy_baseline.txt` (29 tests OK; all
17 scripts `--help` exit 0; `run_pipeline.py --synthetic-demo` writes a video +
1 alert). Nothing below has been executed yet.

## Summary of what I propose

- **Archive 2 obsolete notebooks** (Kaggle is no longer used; `colab_setup.md`
  is superseded by `colab_run_all.md`) → `docs/archive/`.
- **Add `src/common.py`** for shared boilerplate (5 class names, seed, thread
  caps, hardware print, `default_work_dir`, `resolve_root`, CVAT-zip writer) and
  have scripts import it. No behaviour change.
- **No script renames or merges.** Every command name in
  `notebooks/colab_run_all.md` keeps working unchanged. `class_balance.py` and
  `fix_imbalance.py` overlap but stay separate (merging two notebook-called
  scripts adds wrapper risk for little gain); they'll just share `resolve_root`
  via `common.py`.
- **Add `.gitattributes` (`* text=auto`)** and normalise the CRLF-only diff.
- **Requirements:** already pinned and all packages are used — only tidy
  comments, nothing removed.
- **No tracked dead files** and **no `c:\Users\...` paths** exist in `src/`
  (checked). `__pycache__`/*.pyc are already gitignored.

No files are DELETEd. Net file change: **+2** (`common.py`, `.gitattributes`),
**2 moved** to `docs/archive/`.

## Protected — never touched (per your rule)

`data/` (all of it, incl. `split.json`, `labels_original/`, `review/`,
`sh17_names.txt`), `weights/`, any `results/*.csv|*.json`, `docs/CCP.docx`,
Google Drive. No git history rewrite.

## Full inventory (every tracked file)

| File | Purpose | Called by | Decision — reason |
|---|---|---|---|
| `.gitignore` | ignore rules | git | **KEEP** |
| `.gitattributes` | *(new)* line-ending policy | git | **ADD** `* text=auto` — fixes CRLF churn |
| `README.md` | project readme (stale) | humans | **KEEP + rewrite** (Phase 2.6) to real state |
| `requirements.txt` | Kaggle/Colab deps, no torch | both notebooks, humans | **KEEP** — all pinned & used; tidy comments only |
| `requirements-local.txt` | local deps + CPU torch | local install | **KEEP** — pinned & used |
| `data/.gitkeep` | keep empty dir | git | **KEEP** (protected) |
| `data/local/split.json` | video train/test split | build_cvat_zips, apply_review | **KEEP** (protected) |
| `data/sh17_names.txt` | SH17 class names ref | humans | **KEEP** (protected) |
| `docs/CCP.docx` | assignment brief | humans | **KEEP** (protected) |
| `docs/PROGRESS.md` | progress log | humans | **KEEP + update** (Phase 2.6) |
| `docs/tidy_baseline.txt` | *(new)* Phase-0 baseline | this task | **KEEP** (verification record) |
| `docs/TIDY_PLAN.md` | *(this file)* | you | **KEEP** |
| `notebooks/colab_run_all.md` | **canonical** resumable Colab runner | you (Colab) | **KEEP** — the one runner |
| `notebooks/colab_setup.md` | older simple Colab smoke guide | — (doc only) | **ARCHIVE** → `docs/archive/` — superseded by colab_run_all; normalise CRLF on move |
| `notebooks/kaggle_setup.md` | Kaggle guide | — (doc only) | **ARCHIVE** → `docs/archive/` — Kaggle no longer used |
| `src/train_detector.py` | train yolo11m / rtdetr-l | colab_run_all ×3 | **KEEP** — core; use common.py |
| `src/evaluate.py` | test-split mAP | colab_run_all | **KEEP** — use common.py |
| `src/benchmark_fps.py` | FPS benchmark | colab_run_all | **KEEP** — use common.py |
| `src/compare.py` | comparison table/chart | colab_run_all | **KEEP** — use common.py |
| `src/fix_imbalance.py` | oversample train list | colab_run_all | **KEEP** — share `resolve_root` via common.py |
| `src/class_balance.py` | measure class balance | (was kaggle only) | **KEEP** — useful standalone; loses its notebook caller when kaggle is archived (noted) |
| `src/build_dataset.py` | SH17 → 5-class ppe5 | tested; docs | **KEEP** — use common.py |
| `src/inspect_sh17.py` | inspect SH17 dataset | (was kaggle) | **KEEP** — move `default_work_dir` to common.py, re-export for safety |
| `src/check_pseudolabels.py` | QA of derived labels | manual | **KEEP** — only one such script (no duplicate to merge); use common.py |
| `src/extract_frames.py` | sample+dedup video frames | local | **KEEP** — use common.py (threads/seed) |
| `src/video_info.py` | list video properties | local | **KEEP** — use common.py (threads) |
| `src/prelabel.py` | draft labels for local frames | local; apply_review imports it | **KEEP** — share class names + CVAT-zip writer via common.py |
| `src/build_cvat_zips.py` | per-split CVAT zips | local | **KEEP** — share CVAT-zip writer via common.py |
| `src/apply_review.py` | apply manual label review | local | **KEEP** — already imports prelabel; use common.py |
| `src/run_pipeline.py` | full pipeline + synthetic demo | manual; tested path | **KEEP** — use common.py (seed/class names) |
| `src/associate.py` | PPE↔person association | tested (test_associate) | **KEEP** — use common.py class names |
| `src/violation.py` | zone + alert logic | tested (test_violation) | **KEEP** — use common.py class names |
| `tests/test_associate.py` | unit tests | unittest | **KEEP** |
| `tests/test_build_dataset.py` | unit tests | unittest | **KEEP** |
| `tests/test_violation.py` | unit tests | unittest | **KEEP** |

## Proposed `src/common.py` (dedup targets, behaviour unchanged)

| Helper | Replaces duplication in |
|---|---|
| `CLASS_NAMES` = [person, helmet, no_helmet, vest, no_vest] + ids | 10 scripts define this inline |
| `set_seed(42)` | 6 scripts (`np.random.seed`, `SEED=42`, …) |
| `cap_threads(2)` (cv2 + torch) | 3 local scripts (`setNumThreads`, `set_num_threads`) |
| `report_environment()` (python/torch/CUDA/GPU print) | 4 scripts |
| `default_work_dir()` | currently in inspect_sh17, imported by 8 scripts → move here, keep re-export |
| `resolve_root(cfg, data_path)` | class_balance + fix_imbalance |
| `write_cvat_yolo_zip(...)` | prelabel + build_cvat_zips (identical obj.names/obj.data/train.txt layout) |

Each script keeps its own CLI, arguments, defaults and outputs byte-for-byte;
only the *source of these helpers* moves.

## Requirements (checked — nothing to remove)

All pinned and all used: `ultralytics, opencv-python, numpy, PyYAML,
matplotlib, pillow, lap` (lap = ByteTrack runtime dep). `requirements-local.txt`
adds pinned CPU `torch/torchvision`. Only action: align the comments so both
files read consistently.

## Phase 2 order (after your OK), test after each commit

1. Add `.gitattributes`; archive `colab_setup.md` + `kaggle_setup.md` → `docs/archive/`; normalise CRLF.
2. Add `src/common.py`; point scripts at it (no behaviour change).
3. (No merges — see above.)
4. Confirm no hardcoded absolute paths remain (none found; keep `default_work_dir` logic).
5. Tidy requirements comments; confirm pins.
6. Rewrite `README.md` + update `docs/PROGRESS.md`.

## STOP — awaiting your OK to start Phase 2
