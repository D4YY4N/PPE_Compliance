"""
ppe_core.py  —  the per-frame PPE pipeline shared by run_pipeline.py (command line)
and dashboard.py (Streamlit).

One PPEPipeline object handles one video stream:

    detect (trained model)  ->  track persons (ByteTrack)  ->  associate PPE to
    persons  ->  violation logic (zone + smoothing + 3 s rule)  ->  privacy
    (face blur)  ->  draw  ->  alert snapshot (blurred JPEG) when an alert fires

Every stage is timed so the per-stage cost can be reported.

Compatible with Python 3.11+.
"""

import os
import sys
import time
import datetime as dt

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from associate import associate_frame                       # noqa: E402
from violation import (                                     # noqa: E402
    ViolationMonitor, bottom_center, raw_violations_from_status,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_FACE_MODEL = os.path.join(PROJECT_ROOT, "weights", "face_detection_yunet_2023mar.onnx")
PPE_CLASSES = ("helmet", "no_helmet", "vest", "no_vest")

# Colors (BGR)
C_OK = (0, 180, 0)
C_UNKNOWN = (0, 170, 255)
C_VIOLATION = (0, 0, 230)
C_ZONE = (0, 220, 220)
C_ALERT = (0, 0, 255)


# --------------------------------------------------------------------------- #
# Zone
# --------------------------------------------------------------------------- #
def default_zone(width, height):
    """Danger zone = whole frame (used when no zone file is given)."""
    return [(0, 0), (width, 0), (width, height), (0, height)]


def scale_zone(polygon, width, height):
    """A zone whose points are all within 0..1 is a fraction of the frame
    (fits any resolution); anything else is taken as pixels."""
    pts = [(float(x), float(y)) for x, y in polygon]
    if all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in pts):
        return [(x * width, y * height) for x, y in pts]
    return pts


# --------------------------------------------------------------------------- #
# PLACEHOLDER PPE  (only for --synthetic-demo / models without PPE classes)
# --------------------------------------------------------------------------- #
def placeholder_ppe(persons, tids, mode):
    """Return a ppe_by_class dict for one frame from scripted rules.

      mode='none'      -> no PPE boxes (everyone 'unknown', no violations)
      mode='compliant' -> everyone gets a helmet + vest
      mode='demo'      -> even track IDs are missing their helmet, odd IDs are compliant
    """
    ppe = {c: [] for c in PPE_CLASSES}
    if mode == "none":
        return ppe
    for box, tid in zip(persons, tids):
        x1, y1, x2, y2 = box
        w = x2 - x1
        h = y2 - y1
        head = (x1 + 0.3 * w, y1 + 0.02 * h, x1 + 0.7 * w, y1 + 0.18 * h)
        torso = (x1 + 0.25 * w, y1 + 0.35 * h, x1 + 0.75 * w, y1 + 0.65 * h)
        if mode == "compliant":
            ppe["helmet"].append(head)
            ppe["vest"].append(torso)
        elif mode == "demo":
            if tid % 2 == 0:
                ppe["no_helmet"].append(head)
            else:
                ppe["helmet"].append(head)
            ppe["vest"].append(torso)
    return ppe


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def draw_zone(frame, polygon, name="DANGER ZONE"):
    pts = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(frame, [pts], isClosed=True, color=C_ZONE, thickness=2)
    cv2.putText(frame, name.upper(), (int(polygon[0][0]) + 5, int(polygon[0][1]) + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, C_ZONE, 2, cv2.LINE_AA)


def draw_person(frame, box, tid, helmet, vest):
    x1, y1, x2, y2 = [int(v) for v in box]
    non_compliant = (helmet == "no_helmet") or (vest == "no_vest")
    unknown = (helmet == "unknown") and (vest == "unknown")
    color = C_VIOLATION if non_compliant else (C_UNKNOWN if unknown else C_OK)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"ID {tid}  H:{helmet}  V:{vest}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, label, (x1 + 3, max(10, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    fx, fy = bottom_center(box)
    cv2.circle(frame, (int(fx), int(fy)), 4, color, -1)


def draw_alert_banner(frame, new_alerts, total_alerts):
    if new_alerts:
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), C_ALERT, -1)
        txt = "ALERT: " + ", ".join(
            f"ID {a['track_id']} {a['violation_type']}" for a in new_alerts)
        cv2.putText(frame, txt[:120], (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"alerts: {total_alerts}", (8, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Privacy: face blur (OpenCV YuNet face detector)
# --------------------------------------------------------------------------- #
class FaceBlurrer:
    """Finds faces with YuNet and pixelates them.

    mode='persons' (default): search only inside each tracked person's box
    (slightly widened; `person_frac` = how much of its height, 1.0 = all, so
    faces of workers bending over are found too), each crop resized to
    `crop_side` pixels. Cheaper than the full frame, and finds small faces of
    distant workers.
    mode='full': search the whole frame shrunk to `max_side` pixels (also
    catches faces of people the detector missed, but costs more and misses
    small faces). mode='both': union of the two (safest, costs the most)."""

    def __init__(self, model_path=DEFAULT_FACE_MODEL, score=0.6, max_side=640,
                 mode="persons", crop_side=320, person_frac=1.0):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"face model not found: {model_path}")
        self.model_path = model_path
        self.score = score
        self.max_side = max_side
        self.mode = mode
        self.crop_side = crop_side
        self.person_frac = person_frac
        self.det = None
        self._size = None

    def _detect(self, img, scale, ox=0.0, oy=0.0):
        size = (img.shape[1], img.shape[0])
        if self.det is None:
            self.det = cv2.FaceDetectorYN.create(self.model_path, "", size, self.score, 0.3, 50)
        if size != self._size:
            self.det.setInputSize(size)
            self._size = size
        _, found = self.det.detect(img)
        boxes = []
        if found is not None:
            for f in found:
                x, y, bw, bh = (f[:4] / scale).tolist()
                boxes.append((ox + x, oy + y, ox + x + bw, oy + y + bh))
        return boxes

    def faces(self, frame, persons=None):
        if self.mode == "both":
            return self._faces(frame, persons, "persons") + self._faces(frame, None, "full")
        return self._faces(frame, persons, self.mode)

    def _faces(self, frame, persons, mode):
        h, w = frame.shape[:2]
        if mode == "persons" and persons is not None:
            boxes = []
            for x1, y1, x2, y2 in persons:
                bw, bh = x2 - x1, y2 - y1
                a, b = max(0, int(x1 - 0.1 * bw)), max(0, int(y1 - 0.05 * bh))
                c, d = min(w, int(x2 + 0.1 * bw)), min(h, int(y1 + self.person_frac * bh))
                if c - a < 8 or d - b < 8:
                    continue
                crop = frame[b:d, a:c]
                s = min(3.0, self.crop_side / max(c - a, d - b))
                crop = cv2.resize(crop, (max(8, int((c - a) * s)), max(8, int((d - b) * s))))
                boxes += self._detect(crop, s, a, b)
            return boxes
        s = min(1.0, self.max_side / max(h, w))
        small = cv2.resize(frame, (int(w * s), int(h * s))) if s < 1.0 else frame
        return self._detect(small, s)

    @staticmethod
    def blur(frame, boxes, pad=0.15):
        h, w = frame.shape[:2]
        for x1, y1, x2, y2 in boxes:
            px, py = pad * (x2 - x1), pad * (y2 - y1)
            a, b = max(0, int(x1 - px)), max(0, int(y1 - py))
            c, d = min(w, int(x2 + px)), min(h, int(y2 + py))
            if c - a < 2 or d - b < 2:
                continue
            roi = frame[b:d, a:c]
            small = cv2.resize(roi, (max(1, (c - a) // 12), max(1, (d - b) // 12)),
                               interpolation=cv2.INTER_LINEAR)
            frame[b:d, a:c] = cv2.resize(small, (c - a, d - b), interpolation=cv2.INTER_NEAREST)
        return frame


def blur_face_bands(frame, persons):
    """Extra privacy for STORED snapshots: pixelate the band where an upright
    person's face is (7%-24% of the box height, middle 70% of its width), so a
    face the detector missed (e.g. side-on) is still hidden. The helmet (top of
    the box) stays visible; the alert record already holds the decision."""
    boxes = []
    for x1, y1, x2, y2 in persons:
        w, h = x2 - x1, y2 - y1
        if h < 1.3 * w:                      # bent over / sitting: face is not in a fixed band
            boxes.append((x1, y1, x2, y1 + 0.6 * h))
        else:
            boxes.append((x1 + 0.15 * w, y1 + 0.07 * h, x2 - 0.15 * w, y1 + 0.24 * h))
    return FaceBlurrer.blur(frame, boxes, pad=0.0)


# --------------------------------------------------------------------------- #
# Robustness: image clean-up before detection
# --------------------------------------------------------------------------- #
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
NOISY_SIGMA = 12.0      # 'auto' denoises a frame whose estimated noise sigma is above this
_NOISE_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def noise_sigma(img):
    """Fast estimate of Gaussian noise sigma in grey levels (Immerkaer 1996),
    on a copy shrunk to 640 px wide so it costs about a millisecond."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if g.shape[1] > 640:
        g = cv2.resize(g, (640, int(g.shape[0] * 640 / g.shape[1])), interpolation=cv2.INTER_NEAREST)
    r = cv2.filter2D(g.astype(np.float32), -1, _NOISE_KERNEL)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2.0) * np.abs(r).mean() / 6.0)


def enhance(img, mode):
    """Return a cleaned-up copy of a BGR image for the detector.

      denoise   : 5x5 Gaussian smoothing (against sensor noise; helped most in
                  results/robustness_*.json)
      auto      : denoise only when the frame is noisy (noise_sigma > NOISY_SIGMA)
      low_light : gamma lift + CLAHE (tested: made dark images WORSE, kept only
                  so the test can be repeated)
      sharpen   : unsharp mask (tested: did not help motion blur)
    """
    if mode in (None, "off", "none"):
        return img
    if mode == "auto":
        if noise_sigma(img) <= NOISY_SIGMA:
            return img
        mode = "denoise"
    if mode == "low_light":
        mean = max(1.0, float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())) / 255.0
        gamma = float(np.clip(np.log(0.45) / np.log(mean), 0.3, 1.0))
        lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], np.uint8)
        out = cv2.LUT(img, lut)
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = _CLAHE.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    if mode == "sharpen":
        blur = cv2.GaussianBlur(img, (0, 0), 3)
        return cv2.addWeighted(img, 1.6, blur, -0.6, 0)
    if mode == "denoise":
        return cv2.GaussianBlur(img, (5, 5), 0)
    raise ValueError(f"unknown enhance mode {mode!r}")


# --------------------------------------------------------------------------- #
# Model + tracker
# --------------------------------------------------------------------------- #
def load_model(weights):
    """Ultralytics model from .pt / .onnx / OpenVINO folder (YOLO or RT-DETR)."""
    from ultralytics import RTDETR, YOLO
    m = YOLO(weights, task="detect")
    if "RTDETR" in type(getattr(m, "model", None)).__name__:
        m = RTDETR(weights)
    return m


def make_tracker(cfg_name="bytetrack.yaml"):
    """A stand-alone ByteTrack with the same settings Ultralytics uses for .track()."""
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace, YAML
    from ultralytics.utils.checks import check_yaml
    cfg = IterableSimpleNamespace(**YAML.load(check_yaml(cfg_name)))
    return BYTETracker(args=cfg), cfg


def model_imgsz(path, default=None):
    """Input size an exported model (OpenVINO folder) was built for, read from its
    metadata.yaml; `default` for .pt files, which accept any size."""
    meta = os.path.join(path, "metadata.yaml") if os.path.isdir(path) else None
    if meta and os.path.isfile(meta):
        import yaml
        sz = (yaml.safe_load(open(meta, encoding="utf-8")) or {}).get("imgsz")
        if sz:
            return int(sz[0] if isinstance(sz, (list, tuple)) else sz)
    return default


def model_names(model):
    """{id: name} of an Ultralytics model (works for .pt, ONNX and OpenVINO)."""
    return {int(k): str(v) for k, v in model.names.items()}


# --------------------------------------------------------------------------- #
# The pipeline
# --------------------------------------------------------------------------- #
STAGES = ("enhance", "detect", "track", "logic", "privacy", "draw")


class PPEPipeline:
    """One camera stream. Create it once, then call step() for every frame.

    Main settings (the rest are explained in run_pipeline.py --help):
      conf        minimum confidence for helmet / no_helmet / vest / no_vest boxes
      track_conf  minimum confidence for person boxes given to ByteTrack; low on
                  purpose, because ByteTrack's second stage re-uses weak boxes to
                  keep a worker's ID through blur and partial occlusion
      threshold_seconds / rearm_seconds / window_size  the alert rules (violation.py)
    """

    def __init__(self, model, fps, width, height, zone=None, zone_name="Zone A",
                 conf=0.3, track_conf=0.1, imgsz=640, device=None, half=False,
                 window_size=5, threshold_seconds=3.0, tracker="bytetrack.yaml",
                 ppe_mode="auto", person_class=None, blur_faces=True,
                 face_model=DEFAULT_FACE_MODEL, snapshot_dir=None, enhance_mode="off",
                 face_scan="persons", rearm_seconds=2.0, camera="cam1"):
        # --- detector: a path is loaded here; the dashboard passes an already-loaded model
        self.model = load_model(model) if isinstance(model, str) else model
        self.names = model_names(self.model)
        by_name = {v: k for k, v in self.names.items()}
        has_ppe = all(c in by_name for c in PPE_CLASSES)
        if ppe_mode == "auto":                       # trained PPE model -> use its boxes
            ppe_mode = "model" if has_ppe else "demo"
        if ppe_mode == "model" and not has_ppe:
            raise ValueError(f"these weights have no PPE classes ({sorted(by_name)})")
        self.ppe_mode = ppe_mode
        self.person_class = person_class if person_class is not None else by_name.get("person", 0)
        self.conf, self.track_conf = conf, track_conf
        self.imgsz, self.device = imgsz, device
        self.predict_extra = {"half": True} if half else {}   # FP16 only makes sense on a GPU

        # --- danger zone + alert rules (fps turns frame counts into seconds)
        self.fps = float(fps)
        self.zone = scale_zone(zone, width, height) if zone else default_zone(width, height)
        self.zone_name = zone_name
        self.camera = camera
        self.monitor = ViolationMonitor(self.zone, self.fps, window_size=window_size,
                                        threshold_seconds=threshold_seconds,
                                        rearm_seconds=rearm_seconds)

        # --- tracker, privacy, robustness, outputs
        self.tracker, self.tracker_cfg = make_tracker(tracker)
        self.blurrer = FaceBlurrer(face_model, mode=face_scan) if blur_faces else None
        self.enhance_mode = enhance_mode
        self.snapshot_dir = snapshot_dir
        if snapshot_dir:
            os.makedirs(snapshot_dir, exist_ok=True)
        self.total_alerts = 0

    def step(self, frame, frame_idx, draw=True):
        """Process one BGR frame. Returns a dict with the output frame, person
        boxes, track IDs, helmet/vest status per person, new alerts and the
        time each stage took (seconds)."""
        t = {}

        # 1) Robustness: denoise grainy frames (only if enhance_mode asks for it).
        te = time.perf_counter()
        det_in = enhance(frame, self.enhance_mode)
        t0 = time.perf_counter()
        t["enhance"] = t0 - te

        # 2) Detect all 5 classes in one pass. The threshold is the LOWER of the two
        #    so weak person boxes reach the tracker; PPE boxes are filtered in step 4.
        r = self.model.predict(det_in, conf=min(self.track_conf, self.conf), imgsz=self.imgsz,
                               device=self.device, verbose=False, **self.predict_extra)[0]
        det = r.boxes.cpu().numpy()
        t1 = time.perf_counter()
        t["detect"] = t1 - t0

        # 3) Track only the person boxes; each row back is [x1, y1, x2, y2, track_id, ...].
        pmask = det.cls.astype(int) == self.person_class
        tracks = self.tracker.update(det[pmask], frame)
        persons = [(float(x[0]), float(x[1]), float(x[2]), float(x[3])) for x in tracks]
        tids = [int(x[4]) for x in tracks]
        t2 = time.perf_counter()
        t["track"] = t2 - t1

        # 4) PPE boxes by class, keeping only confident ones.
        if self.ppe_mode == "model":
            ppe = {c: [] for c in PPE_CLASSES}
            for b, c, cf in zip(det.xyxy, det.cls.astype(int), det.conf):
                n = self.names.get(int(c))
                if n in ppe and cf >= self.conf:
                    ppe[n].append(tuple(float(v) for v in b))
        else:                                            # scripted PPE (demo / no PPE model)
            ppe = placeholder_ppe(persons, tids, self.ppe_mode)
        return self.logic(frame, persons, tids, ppe, frame_idx, t, draw)

    def logic(self, frame, persons, tids, ppe, frame_idx, t=None, draw=True):
        """Association + violation + privacy + drawing (+ snapshots) for one frame."""
        t = {} if t is None else t

        # 5) Give each helmet/vest box to one person (associate.py), turn that into
        #    raw violations, and let the monitor apply zone + smoothing + 3 s rule.
        t2 = time.perf_counter()
        assoc = associate_frame(persons, ppe)
        tracks = [{"track_id": tid, "point": bottom_center(persons[i]),
                   "violations": raw_violations_from_status(assoc[i]["has_helmet"],
                                                            assoc[i]["has_vest"])}
                  for i, tid in enumerate(tids)]
        new_alerts = self.monitor.update(frame_idx, tracks)
        self.total_alerts += len(new_alerts)
        t3 = time.perf_counter()
        t["logic"] = t3 - t2

        # 6) Privacy: pixelate faces on a copy (the original frame is never kept).
        need_image = draw or bool(new_alerts and self.snapshot_dir)
        out = frame
        if need_image:
            out = frame.copy()
            if self.blurrer is not None:
                self.blurrer.blur(out, self.blurrer.faces(out, persons))
        t4 = time.perf_counter()
        t["privacy"] = t4 - t3

        # 7) Draw boxes (green ok / orange unknown / red missing), zone and alert banner.
        if need_image:
            for i, tid in enumerate(tids):
                draw_person(out, persons[i], tid, assoc[i]["helmet"], assoc[i]["vest"])
            draw_zone(out, self.zone, self.zone_name)
            draw_alert_banner(out, new_alerts, self.total_alerts)

        # 8) Alerts: add camera/zone/clock time and save ONE blurred snapshot per frame
        #    (the stored copy also gets the fixed face-band blur, see blur_face_bands).
        now = dt.datetime.now().isoformat(timespec="seconds")
        snap = None
        for a in new_alerts:
            a.update(camera=self.camera, zone=self.zone_name, wall_time=now, snapshot="")
            if self.snapshot_dir:
                if snap is None:
                    snap = out.copy()
                    if self.blurrer is not None:
                        blur_face_bands(snap, persons)
                name = (f"alert_{self.camera}_f{a['frame']:06d}_id{a['track_id']}_"
                        f"{a['violation_type']}.jpg")
                path = os.path.join(self.snapshot_dir, name)
                cv2.imwrite(path, snap, [cv2.IMWRITE_JPEG_QUALITY, 85])
                a["snapshot"] = path
        t["draw"] = time.perf_counter() - t4
        return {"frame": out, "persons": persons, "tids": tids, "assoc": assoc,
                "new_alerts": new_alerts, "times": t}
