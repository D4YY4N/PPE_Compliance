"""
scaling_test.py  —  Deliverable 2 (bonus): how many camera streams can one laptop serve?

Starts 1, 2 and 4 copies of run_pipeline.py at the same time (one per simulated
camera, all reading the same 1080p test video), waits for them, and reads each
copy's timing JSON. Reports, per stream count:
    fps per stream, total fps, total peak memory (sum of the copies), CPU use.
A stream "keeps up" if it processes >= --target frames per second (10 by default,
e.g. a 30 fps camera with every 3rd frame processed).

Example:
    python src/scaling_test.py --video data/local/bench/H_and_V_Mix_1080p.mp4 ^
        --weights weights/optimized/yolo11m_final_50ep_int8_480_openvino_model --imgsz 480

Results: results/scaling.json. Compatible with Python 3.11+.
"""

import os
import sys
import json
import time
import argparse
import subprocess

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
PIPELINE = os.path.join(PROJECT_ROOT, "src", "run_pipeline.py")


def run_streams(n, args, work):
    """Start n pipeline copies together; return their timing reports."""
    procs, outs = [], []
    for i in range(n):
        out = os.path.join(work, f"scaling_{n}x_{i}.json")
        outs.append(out)
        cmd = [sys.executable, PIPELINE, args.video, "--weights", args.weights,
               "--imgsz", str(args.imgsz), "--max-frames", str(args.frames),
               "--warmup", str(args.warmup),
               "--output", "", "--snapshot-dir", "", "--timing-json", out,
               "--csv", os.path.join(work, f"scaling_{n}x_{i}.csv"), "--camera", f"cam{i + 1}"]
        procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    for p in procs:                          # all copies run at the same time
        p.wait()
    return [json.load(open(o, encoding="utf-8")) for o in outs if os.path.isfile(o)]


def main():
    ap = argparse.ArgumentParser(description="Measure fps and memory with 1, 2 and 4 streams.")
    ap.add_argument("--video", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--streams", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--frames", type=int, default=200, help="Frames each stream processes.")
    ap.add_argument("--warmup", type=int, default=20, help="Frames per stream not timed.")
    ap.add_argument("--cooldown", type=int, default=0,
                    help="Seconds to pause between stream counts (keeps a laptop from overheating).")
    ap.add_argument("--target", type=float, default=10.0, help="fps one stream needs to keep up.")
    args = ap.parse_args()

    work = os.path.join(RESULTS_DIR, "scaling_runs")
    os.makedirs(work, exist_ok=True)
    table = []
    for k, n in enumerate(args.streams):
        if k and args.cooldown:
            time.sleep(args.cooldown)
        reps = run_streams(n, args, work)
        fps = [r["end_to_end_fps"] for r in reps]
        row = {"streams": n, "fps_per_stream": [round(f, 2) for f in fps],
               "min_fps_per_stream": round(min(fps), 2), "total_fps": round(sum(fps), 2),
               "total_peak_memory_mb": round(sum(r["peak_memory_mb"] for r in reps), 1),
               "cpu_use_percent_of_all_cores": round(sum(r["cpu_use_percent_of_all_cores"] for r in reps), 1),
               "all_keep_up": min(fps) >= args.target}
        table.append(row)
        print(f"{n} stream(s): {row['fps_per_stream']} fps each, total {row['total_fps']} fps, "
              f"memory {row['total_peak_memory_mb']} MB, CPU {row['cpu_use_percent_of_all_cores']}%, "
              f"keep up at {args.target} fps: {row['all_keep_up']}", flush=True)

    # cameras one device can serve at the target rate, from the measured total throughput
    best_total = max(r["total_fps"] for r in table)
    out = {"video": os.path.abspath(args.video), "weights": os.path.abspath(args.weights),
           "imgsz": args.imgsz, "frames_per_stream": args.frames, "warmup_frames": args.warmup,
           "cooldown_s": args.cooldown, "target_fps": args.target,
           "results": table,
           "cameras_served_at_target": int(best_total // args.target),
           "note": "Each stream is a separate process reading the same 1080p file; faces blurred "
                   "and frames drawn, no video written. CPU % is summed over the copies."}
    path = os.path.join(RESULTS_DIR, "scaling.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"About {out['cameras_served_at_target']} camera(s) at {args.target} fps each "
          f"(best total {best_total} fps). Saved -> {path}")


if __name__ == "__main__":
    main()
