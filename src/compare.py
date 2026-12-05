"""
compare.py  —  Deliverable 1, Task 2: build the comparison.

Reads the eval_<model>.json and benchmark_<model>.json files produced by
evaluate.py and benchmark_fps.py, and assembles ONE comparison across the two
detectors: a table (saved as both CSV and Markdown) with mAP@0.5, mAP@0.5:0.95,
per-class recall, and the two FPS figures, plus a trade-off chart of accuracy
(mAP@0.5) against speed (FPS) saved as a PNG. This is the single artifact that
answers "which detector, and why" for the technical note.

Needs no GPU. Compatible with Python 3.11-3.13.
"""

import os
import sys
import csv
import json
import argparse

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

PPE_CLASSES = ["person", "helmet", "no_helmet", "vest", "no_vest"]


def load_json(path):
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main():
    ap = argparse.ArgumentParser(description="Compare detectors from eval + benchmark JSONs.")
    ap.add_argument("--models", nargs="+", default=["yolo11m", "rtdetr-l"],
                    help="Model names (match the eval_/benchmark_ file suffixes).")
    args = ap.parse_args()

    rows = []
    for m in args.models:
        ev = load_json(os.path.join(RESULTS_DIR, f"eval_{m}.json"))
        bm = load_json(os.path.join(RESULTS_DIR, f"benchmark_{m}.json"))
        if ev is None:
            print(f"  [skip] missing results/eval_{m}.json")
            continue
        row = {
            "model": m,
            "map50": ev.get("map50"),
            "map50_95": ev.get("map50_95"),
            "mean_precision": ev.get("mean_precision"),
            "mean_recall": ev.get("mean_recall"),
            "pure_fps": (bm or {}).get("pure_model_fps"),
            "e2e_fps": (bm or {}).get("end_to_end_fps"),
        }
        for cls in PPE_CLASSES:
            pc = ev.get("per_class", {}).get(cls, {})
            row[f"recall_{cls}"] = pc.get("recall")
        rows.append(row)

    if not rows:
        print("No eval JSONs found. Run evaluate.py first.")
        sys.exit(2)

    # ---- CSV ----
    cols = (["model", "map50", "map50_95", "mean_precision", "mean_recall",
             "pure_fps", "e2e_fps"] + [f"recall_{c}" for c in PPE_CLASSES])
    csv_path = os.path.join(RESULTS_DIR, "comparison.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # ---- Markdown ----
    def fmt(v):
        return f"{v:.3f}" if isinstance(v, (int, float)) else "-"
    md = ["# Detector comparison (Task 2)", "",
          "| Metric | " + " | ".join(r["model"] for r in rows) + " |",
          "|" + "---|" * (len(rows) + 1)]
    metric_rows = [
        ("mAP@0.5", "map50"), ("mAP@0.5:0.95", "map50_95"),
        ("mean precision", "mean_precision"), ("mean recall", "mean_recall"),
        ("pure model FPS", "pure_fps"), ("end-to-end FPS", "e2e_fps"),
    ]
    for label, key in metric_rows:
        md.append(f"| {label} | " + " | ".join(fmt(r.get(key)) for r in rows) + " |")
    for cls in PPE_CLASSES:
        md.append(f"| recall: {cls} | " +
                  " | ".join(fmt(r.get(f'recall_{cls}')) for r in rows) + " |")
    md_path = os.path.join(RESULTS_DIR, "comparison.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")

    # ---- Trade-off chart: mAP@0.5 vs end-to-end FPS ----
    png_path = os.path.join(RESULTS_DIR, "tradeoff_map_vs_fps.png")
    fig, ax = plt.subplots(figsize=(6, 5))
    for r in rows:
        x = r.get("e2e_fps")
        y = r.get("map50")
        if x is None or y is None:
            continue
        ax.scatter(x, y, s=120)
        ax.annotate(r["model"], (x, y), textcoords="offset points",
                    xytext=(8, 6), fontsize=10)
    ax.set_xlabel("End-to-end FPS  (higher = faster)")
    ax.set_ylabel("mAP@0.5  (higher = more accurate)")
    ax.set_title("Accuracy vs. speed trade-off")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)

    print("Wrote:")
    print(f"  {csv_path}")
    print(f"  {md_path}")
    print(f"  {png_path}")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
