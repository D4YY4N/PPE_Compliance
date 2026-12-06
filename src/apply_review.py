"""
apply_review.py  —  Deliverable 1: apply the manual visual review to labels.

What it does (for the two reviewed TEST videos NO_H_NO_V and H_and_V_Mix only):
    1. Backs up the current labels to data/local/labels_original/ (once).
    2. For every CONFIDENT frame, deletes the helmet/vest boxes the review found
       false and re-derives no_helmet/no_vest with prelabel.py's exact head and
       torso rules (imported, so the geometry cannot drift).
    3. Leaves every UNSURE frame unchanged and lists it in
       results/unsure_review.csv (those frames are excluded from test metrics).
    4. Builds data/local/review/spotcheck_test.zip: 30 random TEST frames drawn
       with the final boxes and class names, so they can be checked in an image
       viewer instead of CVAT.
    5. Prints boxes kept / deleted / re-derived / unsure, per class and per video.

The CONFIDENT/UNSURE lists below are the human review result (see git history).
Frames not listed (empty / background-only) are left unchanged.
"""

import os
import sys
import csv
import glob
import random
import shutil
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
from prelabel import (CLASS_ORDER, PERSON, HELMET, VEST,
                      derive_negatives, to_yolo_line)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES = os.path.join(ROOT, "data/local/frames")
LABELS = os.path.join(ROOT, "data/local/labels")
LABELS_ORIG = os.path.join(ROOT, "data/local/labels_original")
REVIEW_DIR = os.path.join(ROOT, "data/local/review")
RESULTS = os.path.join(ROOT, "results")
SEED = 42

# reviewed TEST videos
VIDEOS = ("NO_H_NO_V", "H_and_V_Mix", "1V_ALL_H", "1H_at_distance")

# ----- human review result -----
CONFIDENT = {
    "NO_H_NO_V": {270, 285, 300, 360, 375, 405, 420, 435},
    "H_and_V_Mix": {24, 36, 72, 132, 144, 156, 168, 180, 192, 204, 216, 252, 264},
    "1V_ALL_H": {90},
    "1H_at_distance": set(),
}
UNSURE = {
    "NO_H_NO_V": {0, 15, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180, 195,
                  210, 225, 240, 255, 315, 330, 345, 390},
    "H_and_V_Mix": {0, 12, 60, 84, 96, 108, 120},
    "1V_ALL_H": {0, 15, 30, 45, 60, 75, 105, 120, 240, 255, 270, 330, 345, 480},
    "1H_at_distance": {0, 30, 45, 60},
}
# How to pick the kept positive boxes on a CONFIDENT frame, per video:
#   drop_all              - every helmet/vest is false (NO_H_NO_V = all violators)
#   keep_vests_top_helmet - keep all vests; keep only the yellow hard hat
#                           (topmost helmet) in the frames listed below
#   keep_all              - helmets are real hard hats, keep all positives
POLICY = {
    "NO_H_NO_V": "drop_all",
    "H_and_V_Mix": "keep_vests_top_helmet",
    "1V_ALL_H": "keep_all",
    "1H_at_distance": "keep_all",
}
KEEP_TOPMOST_HELMET = {"H_and_V_Mix": {24, 36}}

UNSURE_REASON = {
    ("NO_H_NO_V", "default"): "head cut off at top / worker bent over barrow - no_helmet box misses head",
    ("H_and_V_Mix", "default"): "unreliable labels (see review)",
    ("H_and_V_Mix", 0): "worker present but not detected (no label)",
    ("H_and_V_Mix", 60): "worker present but not detected (no label)",
    ("H_and_V_Mix", 12): "bent worker, head not at top of box",
    ("H_and_V_Mix", 84): "workers wear vests not detected -> derived no_vest would be wrong",
    ("H_and_V_Mix", 96): "worker wears a vest not detected -> derived no_vest would be wrong",
    ("H_and_V_Mix", 108): "vest missed + head not visible",
    ("H_and_V_Mix", 120): "second worker's gear ambiguous",
    ("1V_ALL_H", "default"): "worker bent/partial/distant - labels not verifiable",
    ("1V_ALL_H", 30): "green hi-vis vest not detected -> derived no_vest would be wrong",
    ("1V_ALL_H", 45): "green hi-vis vest not detected -> derived no_vest would be wrong",
    ("1V_ALL_H", 60): "green hi-vis vest not detected -> derived no_vest would be wrong",
    ("1V_ALL_H", 0): "worker bent over, helmet not verifiable",
    ("1V_ALL_H", 105): "worker bent over, helmet not verifiable",
    ("1V_ALL_H", 120): "worker's helmet not verifiable",
    ("1V_ALL_H", 15): "partial/edge worker, gear not verifiable",
    ("1V_ALL_H", 75): "partial/edge worker, gear not verifiable",
    ("1V_ALL_H", 240): "workers too distant/small to verify",
    ("1V_ALL_H", 255): "workers too distant/small to verify",
    ("1V_ALL_H", 270): "workers too distant/small to verify",
    ("1V_ALL_H", 330): "workers too distant/small to verify",
    ("1V_ALL_H", 345): "workers too distant/small to verify",
    ("1V_ALL_H", 480): "workers too distant/small to verify",
    ("1H_at_distance", "default"): "worker small/distant on machine + undetected background workers",
}

CLASS_COLORS = {0: (0, 200, 0), 1: (255, 80, 80), 2: (0, 0, 255),
                3: (0, 165, 255), 4: (200, 0, 200)}  # BGR


def frame_num(name):
    return int(os.path.splitext(name)[0].rsplit("_", 1)[1])


def load_boxes(label_path, w, h):
    rows = []
    if not os.path.isfile(label_path):
        return rows
    for ln in open(label_path, encoding="utf-8"):
        p = ln.split()
        if len(p) != 5:
            continue
        c = int(p[0]); cx, cy, bw, bh = map(float, p[1:])
        x1 = (cx - bw / 2) * w; y1 = (cy - bh / 2) * h
        x2 = (cx + bw / 2) * w; y2 = (cy + bh / 2) * h
        rows.append({"cls": c, "box": (x1, y1, x2, y2), "conf": 1.0})
    return rows


def apply_frame(video, rows, keep_top):
    """Apply the review rules to one confident frame.

    Returns (final_boxes, kept[5], deleted[5], rederived[5])."""
    kept = [0] * 5; deleted = [0] * 5; rederived = [0] * 5
    persons = [r for r in rows if r["cls"] == PERSON]
    helmets = [r for r in rows if r["cls"] == HELMET]
    vests = [r for r in rows if r["cls"] == VEST]

    policy = POLICY[video]
    if policy == "drop_all":
        kept_pos = []                                # all violators: drop all
        deleted[HELMET] += len(helmets)
        deleted[VEST] += len(vests)
    elif policy == "keep_vests_top_helmet":
        kept_pos = list(vests)                       # all vests are true
        if keep_top and helmets:                     # keep only the yellow hat
            kept_pos.append(min(helmets, key=lambda r: r["box"][1]))
            deleted[HELMET] += len(helmets) - 1
        else:
            deleted[HELMET] += len(helmets)
    else:                                            # keep_all (real hard hats)
        kept_pos = list(helmets) + list(vests)

    for r in persons:
        kept[PERSON] += 1
    for r in kept_pos:
        kept[r["cls"]] += 1

    negatives = derive_negatives(persons, kept_pos)
    for d in negatives:
        rederived[d["cls"]] += 1
    final = persons + kept_pos + negatives
    return final, kept, deleted, rederived


def main():
    random.seed(SEED)
    os.makedirs(RESULTS, exist_ok=True)

    # 1. back up originals once
    if not os.path.isdir(LABELS_ORIG):
        shutil.copytree(LABELS, LABELS_ORIG)
        print(f"backed up originals -> {LABELS_ORIG}")
    else:
        print(f"originals already backed up at {LABELS_ORIG} (kept)")

    stats = {v: {"kept": [0] * 5, "deleted": [0] * 5,
                 "rederived": [0] * 5, "unsure": [0] * 5}
             for v in VIDEOS}
    unsure_rows = []

    # Read pristine labels from the backup and write results to LABELS, so this
    # script is idempotent no matter how often it is re-run.
    for video in VIDEOS:
        for ip in sorted(glob.glob(os.path.join(FRAMES, video, "*.jpg"))):
            name = os.path.basename(ip)
            n = frame_num(name)
            src_lp = os.path.join(LABELS_ORIG, video, os.path.splitext(name)[0] + ".txt")
            dst_lp = os.path.join(LABELS, video, os.path.splitext(name)[0] + ".txt")
            im = cv2.imread(ip); h, w = im.shape[:2]
            rows = load_boxes(src_lp, w, h)

            if n in UNSURE.get(video, set()):
                for r in rows:
                    stats[video]["unsure"][r["cls"]] += 1
                reason = UNSURE_REASON.get(
                    (video, n), UNSURE_REASON.get((video, "default"), "unreliable labels"))
                unsure_rows.append({"video": video, "frame": name, "reason": reason})
                continue
            if n not in CONFIDENT.get(video, set()):
                continue  # empty / background-only: leave unchanged

            keep_top = n in KEEP_TOPMOST_HELMET.get(video, set())
            final, kept, deleted, rederived = apply_frame(video, rows, keep_top)

            for i in range(5):
                stats[video]["kept"][i] += kept[i]
                stats[video]["deleted"][i] += deleted[i]
                stats[video]["rederived"][i] += rederived[i]

            os.makedirs(os.path.dirname(dst_lp), exist_ok=True)
            with open(dst_lp, "w", encoding="utf-8") as fh:
                fh.write("\n".join(to_yolo_line(d, w, h) for d in final))

    # 3. unsure CSV
    unsure_csv = os.path.join(RESULTS, "unsure_review.csv")
    with open(unsure_csv, "w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=["video", "frame", "reason"])
        wtr.writeheader(); wtr.writerows(unsure_rows)

    # 4. spotcheck zip: 30 random TEST frames with final boxes + class names
    build_spotcheck()

    # 5. report
    print("\n" + "=" * 64)
    print("REVIEW RESULT  (boxes per class)")
    print("=" * 64)
    for v in VIDEOS:
        s = stats[v]
        print(f"\n[{v}]")
        print(f"  {'class':<10} {'kept':>6} {'deleted':>8} {'rederived':>10} {'unsure':>7}")
        for i, nm in enumerate(CLASS_ORDER):
            print(f"  {nm:<10} {s['kept'][i]:>6} {s['deleted'][i]:>8} "
                  f"{s['rederived'][i]:>10} {s['unsure'][i]:>7}")
        print(f"  {'TOTAL':<10} {sum(s['kept']):>6} {sum(s['deleted']):>8} "
              f"{sum(s['rederived']):>10} {sum(s['unsure']):>7}")
    n_unsure = len(unsure_rows)
    print(f"\nUNSURE frames (left unchanged, excluded from test metrics): {n_unsure}")
    print(f"  -> {unsure_csv}")
    print(f"spotcheck -> {os.path.join(REVIEW_DIR, 'spotcheck_test.zip')}")


def build_spotcheck():
    import json
    split = json.load(open(os.path.join(ROOT, "data/local/split.json"), encoding="utf-8"))
    test_videos = split["test"]
    unsure_frames = set()
    for v in UNSURE:
        for n in UNSURE[v]:
            unsure_frames.add((v, n))

    all_frames = []
    for v in test_videos:
        for ip in sorted(glob.glob(os.path.join(FRAMES, v, "*.jpg"))):
            all_frames.append((v, ip))
    random.shuffle(all_frames)
    pick = all_frames[:30]

    os.makedirs(REVIEW_DIR, exist_ok=True)
    tmp = os.path.join(REVIEW_DIR, "spotcheck_frames")
    os.makedirs(tmp, exist_ok=True)
    out_paths = []
    for v, ip in pick:
        name = os.path.basename(ip)
        im = cv2.imread(ip); h, w = im.shape[:2]
        lp = os.path.join(LABELS, v, os.path.splitext(name)[0] + ".txt")
        for r in load_boxes(lp, w, h):
            x1, y1, x2, y2 = [int(t) for t in r["box"]]
            col = CLASS_COLORS[r["cls"]]
            cv2.rectangle(im, (x1, y1), (x2, y2), col, 2)
            cv2.putText(im, CLASS_ORDER[r["cls"]], (x1, max(14, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
        if (v, frame_num(name)) in unsure_frames:
            cv2.putText(im, "UNSURE (excluded from metrics)", (8, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        op = os.path.join(tmp, f"{v}__{name}")
        cv2.imwrite(op, im); out_paths.append(op)

    zpath = os.path.join(REVIEW_DIR, "spotcheck_test.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for op in out_paths:
            zf.write(op, os.path.basename(op))


if __name__ == "__main__":
    main()
