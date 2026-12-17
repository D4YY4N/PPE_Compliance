"""
track_eval.py  —  Deliverable 1: score person tracking against MOT ground truth.

Usage:
    python src/track_eval.py
    python src/track_eval.py --weights path/to/final_best.pt

What it does:
    1. Runs the detector (--weights, person class only) with ByteTrack over the
       whole video, one frame at a time on 2 CPU threads by default.
    2. Reads the CVAT "MOT 1.1" ground truth (gt.txt: frame, id, x, y, w, h, ...).
       CVAT numbers frames from 1, so video frame 0 is GT frame 1 (--gt-base).
    3. Matches tracks to ground truth at IoU >= 0.5 and scores MOTA, IDF1 and ID
       switches with py-motmetrics, over the frames the ground truth covers.
    4. Saves results/tracking_eval.json with the weights, the run recorded inside
       the weights file, every setting, and the caveats it found.

py-motmetrics does the scoring; the IoU distance is computed here because its
iou_matrix helper uses np.asfarray, which NumPy 2 removed.

Compatible with Python 3.11-3.13.
"""

import os
import sys
import json
import time
import hashlib
import argparse
import collections

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
LOCAL = os.path.join(PROJECT_ROOT, "data", "local")


def read_mot(path):
    """{frame: [(track_id, x, y, w, h), ...]} from a MOT 1.1 gt.txt."""
    gt = collections.defaultdict(list)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = line.strip().split(",")
            if len(r) < 6:
                continue
            if len(r) >= 7 and float(r[6]) == 0:      # "not considered" rows
                continue
            gt[int(float(r[0]))].append((int(float(r[1])), *map(float, r[2:6])))
    return gt


def iou_distance(gt_boxes, hyp_boxes, min_iou):
    """1 - IoU for xywh boxes; NaN where IoU < min_iou (= cannot match)."""
    d = np.full((len(gt_boxes), len(hyp_boxes)), np.nan)
    for i, (gx, gy, gw, gh) in enumerate(gt_boxes):
        for j, (hx, hy, hw, hh) in enumerate(hyp_boxes):
            iw = max(0.0, min(gx + gw, hx + hw) - max(gx, hx))
            ih = max(0.0, min(gy + gh, hy + hh) - max(gy, hy))
            inter = iw * ih
            union = gw * gh + hw * hh - inter
            iou = inter / union if union > 0 else 0.0
            if iou >= min_iou:
                d[i, j] = 1.0 - iou
    return d


def weights_info(path):
    """File name, md5 and the training run recorded inside an Ultralytics .pt."""
    info = {"path": os.path.abspath(path), "file": os.path.basename(path.rstrip("/\\"))}
    if os.path.isdir(path):                       # exported model folder (e.g. OpenVINO)
        info["format"] = "exported folder"
        info["recorded_run"] = "exported model folder (no training record inside)"
        return info
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    info["md5"] = h.hexdigest()
    try:
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        a = ck.get("train_args") or {}
        net = ck.get("ema") or ck.get("model")
        info["recorded_run"] = {
            "name": a.get("name"), "model": a.get("model"), "epochs": a.get("epochs"),
            "fraction": a.get("fraction"), "architecture": type(net).__name__ if net is not None else None,
        }
    except Exception as exc:                          # informative only
        info["recorded_run"] = f"could not read: {exc}"
    return info


def load_model(weights):
    from ultralytics import RTDETR, YOLO
    m = YOLO(weights)
    # YOLO() also opens RT-DETR checkpoints; keep the right wrapper either way.
    if "RTDETR" in type(m.model).__name__:
        m = RTDETR(weights)
    return m


def main():
    ap = argparse.ArgumentParser(description="Score ByteTrack person tracking with MOT metrics.")
    ap.add_argument("--weights", default=os.path.join(PROJECT_ROOT, "weights", "yolo11m_final_50ep.pt"))
    ap.add_argument("--video", default=os.path.join(LOCAL, "Videos", "H_and_V_Mix.mp4"))
    ap.add_argument("--gt", default=os.path.join(LOCAL, "track", "job2_video", "gt", "gt.txt"))
    ap.add_argument("--gt-base", type=int, default=1,
                    help="Frame number the ground truth gives the first video frame (CVAT MOT = 1).")
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--conf", type=float, default=0.1,
                    help="Detector threshold; ByteTrack keeps low-score boxes for its second pass.")
    ap.add_argument("--match-iou", type=float, default=0.5, help="IoU needed to count a match.")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads (keeps the laptop cool).")
    ap.add_argument("--out", default=os.path.join(RESULTS_DIR, "tracking_eval.json"))
    args = ap.parse_args()

    import cv2
    import torch
    cv2.setNumThreads(args.threads)
    torch.set_num_threads(args.threads)
    import motmetrics as mm

    for p in (args.weights, args.video, args.gt):
        if not (os.path.isfile(p) or (p == args.weights and os.path.isdir(p))):
            print(f"ERROR: file not found: {p}")
            sys.exit(2)

    gt = read_mot(args.gt)
    gt_frames = sorted(gt)
    first, last = gt_frames[0], gt_frames[-1]

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    header_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    model = load_model(args.weights)
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    person = [i for i, n in names.items() if n == "person"]
    if not person:
        print(f"ERROR: the model has no 'person' class: {names}")
        sys.exit(2)

    winfo = weights_info(args.weights)
    print("=" * 70)
    print("TRACKING EVALUATION")
    print("=" * 70)
    print(f"  weights : {winfo['file']}  (run inside the file: {winfo['recorded_run']})")
    print(f"  video   : {args.video}  ({fps:.2f} fps)")
    print(f"  tracker : {args.tracker}, person class id {person[0]}, conf {args.conf}, "
          f"imgsz {args.imgsz}, match IoU {args.match_iou}")

    # ---- run detector + ByteTrack, one frame at a time ----
    hyp = {}                                  # frame number -> [(track_id, x, y, w, h), ...]
    t0 = time.time()
    n = 0
    for n, res in enumerate(model.track(source=args.video, stream=True, persist=True,
                                        tracker=args.tracker, classes=person, conf=args.conf,
                                        imgsz=args.imgsz, device=args.device, verbose=False), 1):
        boxes = []
        b = res.boxes
        if b is not None and b.id is not None:
            for tid, (x1, y1, x2, y2) in zip(b.id.int().tolist(), b.xyxy.tolist()):
                boxes.append((tid, x1, y1, x2 - x1, y2 - y1))
        hyp[n - 1 + args.gt_base] = boxes
        if n % 50 == 0:
            print(f"    {n} frames, {time.time() - t0:.0f}s")
    decoded = n
    print(f"  tracked {decoded} frames in {time.time() - t0:.0f}s")

    # ---- score frames first..last of the ground truth ----
    # For every frame: which ground-truth worker matches which tracked box (IoU >= match-iou).
    # From these matches py-motmetrics counts misses, false positives and ID switches:
    #   MOTA = 1 - (misses + false positives + ID switches) / ground-truth boxes
    #   IDF1 = how often a worker keeps the SAME track ID over the whole clip
    acc = mm.MOTAccumulator(auto_id=False)
    scored = list(range(first, last + 1))
    for f in scored:
        g = gt.get(f, [])
        h = hyp.get(f, [])
        acc.update([x[0] for x in g], [x[0] for x in h],
                   iou_distance([x[1:] for x in g], [x[1:] for x in h], args.match_iou),
                   frameid=f)
    mh = mm.metrics.create()
    keys = ["mota", "motp", "idf1", "idp", "idr", "num_switches", "num_false_positives",
            "num_misses", "num_objects", "num_unique_objects", "mostly_tracked",
            "partially_tracked", "mostly_lost", "precision", "recall", "num_fragmentations"]
    s = mh.compute(acc, metrics=keys, name="tracking").iloc[0].to_dict()
    metrics = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in s.items()}
    motp = metrics.pop("motp")                       # mean (1 - IoU) of matched boxes
    metrics["motp_iou"] = None if motp != motp else 1.0 - motp

    # ---- caveats ----
    empty_in_range = [f for f in scored if not gt.get(f)]
    caveats = []
    if empty_in_range:
        runs, start = [], empty_in_range[0]
        for a, b in zip(empty_in_range, empty_in_range[1:] + [None]):
            if b != a + 1:
                runs.append(f"{start}-{a}" if a != start else f"{a}")
                if b is not None:
                    start = b
        fp_there = sum(len(hyp.get(f, [])) for f in empty_in_range)
        caveats.append(f"Ground truth has no boxes in frames {', '.join(runs)} "
                       f"({len(empty_in_range)} frames); every track there counts as a false "
                       f"positive ({fp_there} track boxes).")
    if decoded > last - args.gt_base + 1:
        extra = sum(len(hyp.get(f, [])) for f in range(last + 1, decoded + args.gt_base))
        caveats.append(f"Video has {decoded} frames but ground truth stops at frame {last}; "
                       f"frames after it are not scored ({extra} track boxes ignored).")
    if header_frames != decoded:
        caveats.append(f"Video header says {header_frames} frames, {decoded} could be decoded.")
    rr = winfo.get("recorded_run")
    if isinstance(rr, dict) and rr.get("name") and "smoke" in str(rr.get("name")):
        caveats.append(f"These weights are a smoke-test run ({rr}); do not report as final.")

    out = {
        "weights": winfo,
        "video": os.path.basename(args.video), "fps": fps,
        "video_frames_decoded": decoded, "video_frames_header": header_frames,
        "ground_truth": {"file": os.path.relpath(args.gt, PROJECT_ROOT).replace("\\", "/"),
                         "frame_base": args.gt_base, "first_frame": first, "last_frame": last,
                         "frames_with_boxes": len(gt_frames),
                         "tracks": len({x[0] for v in gt.values() for x in v}),
                         "boxes": sum(len(v) for v in gt.values())},
        "settings": {"tracker": args.tracker, "classes": ["person"], "conf": args.conf,
                     "imgsz": args.imgsz, "match_iou": args.match_iou, "device": args.device,
                     "threads": args.threads, "frames_scored": f"{first}-{last}"},
        "metrics": metrics,
        "caveats": caveats,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    print("\n" + "=" * 70)
    print(f"RESULTS  (frames {first}-{last}, IoU >= {args.match_iou})")
    print("=" * 70)
    print(f"  MOTA          : {metrics['mota']:.3f}")
    print(f"  IDF1          : {metrics['idf1']:.3f}")
    print(f"  ID switches   : {metrics['num_switches']}")
    print(f"  false pos.    : {metrics['num_false_positives']}   misses: {metrics['num_misses']}"
          f"   of {metrics['num_objects']} GT boxes ({metrics['num_unique_objects']} tracks)")
    print(f"  precision     : {metrics['precision']:.3f}   recall: {metrics['recall']:.3f}")
    for c in caveats:
        print(f"  CAVEAT: {c}")
    print(f"\n  Saved -> {args.out}")


if __name__ == "__main__":
    main()
