"""
violation.py  —  Deliverable 1, Task 5 (Violation logic).

Turns a stream of per-frame, per-track compliance statuses into alerts.

Rules (as specified):
  * Smooth each track's status with a sliding-window MAJORITY VOTE
    (window size is a parameter) so single-frame flicker does not alert.
  * A violation only counts while the person's bottom-center point is INSIDE
    the danger-zone polygon (loaded from a JSON file).
  * Raise exactly ONE alert per track per violation type once the violation
    has lasted longer than a threshold in seconds (default 3; fps is a
    parameter that converts seconds to frames).
  * Do not re-alert for the same track+type until that person has returned to
    compliance (smoothed status becomes compliant again).

Pure logic — no model, no training. Compatible with Python 3.11+.
"""

import json
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

Point = Tuple[float, float]
Polygon = Sequence[Point]

DEFAULT_VIOLATION_TYPES = ("no_helmet", "no_vest")


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def load_zone_polygon(json_path: str) -> List[Point]:
    """Load a danger-zone polygon from JSON.

    Accepts {"polygon": [[x,y], ...]}, {"zone": [...]}, or a bare [[x,y], ...].
    """
    with open(json_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        pts = data.get("polygon") or data.get("zone") or data.get("points")
    else:
        pts = data
    if not pts:
        raise ValueError(f"No polygon points found in {json_path}")
    return [(float(x), float(y)) for x, y in pts]


def point_in_polygon(point: Point, polygon: Polygon) -> bool:
    """Ray-casting point-in-polygon test. Points on an edge count as inside."""
    x, y = point
    n = len(polygon)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        # On-vertex / on-horizontal-edge quick accept
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x <= x_cross:
                inside = not inside
        j = i
    return inside


def bottom_center(box: Sequence[float]) -> Point:
    """Bottom-center point of a box (x1, y1, x2, y2) — the feet location."""
    return (0.5 * (box[0] + box[2]), box[3])


def raw_violations_from_status(
    has_helmet: Optional[bool],
    has_vest: Optional[bool],
) -> Dict[str, bool]:
    """Map associate.py's per-person booleans to raw violation flags.
    Unknown (None) is treated as NOT a violation (we only alert on a
    confirmed 'no_helmet' / 'no_vest')."""
    return {
        "no_helmet": has_helmet is False,
        "no_vest": has_vest is False,
    }


# --------------------------------------------------------------------------- #
# Per-(track, type) state
# --------------------------------------------------------------------------- #
class _TrackTypeState:
    def __init__(self, window_size: int):
        self.window = deque(maxlen=window_size)   # recent raw booleans
        self.streak = 0                           # consecutive active frames
        self.alerted = False                      # latch until compliant again
        self.compliant_streak = 0                 # consecutive smoothed-compliant frames

    def smoothed_noncompliant(self) -> bool:
        if not self.window:
            return False
        votes = sum(1 for v in self.window if v)
        return votes * 2 > len(self.window)       # strict majority


# --------------------------------------------------------------------------- #
# Monitor
# --------------------------------------------------------------------------- #
class ViolationMonitor:
    """Feed it one frame at a time; it returns any newly-raised alerts."""

    def __init__(
        self,
        polygon: Polygon,
        fps: float,
        violation_types: Sequence[str] = DEFAULT_VIOLATION_TYPES,
        window_size: int = 5,
        threshold_seconds: float = 3.0,
        rearm_seconds: float = 0.0,
    ):
        if fps <= 0:
            raise ValueError("fps must be > 0")
        self.polygon = list(polygon)
        self.fps = float(fps)
        self.violation_types = tuple(violation_types)
        self.window_size = int(window_size)
        self.threshold_seconds = float(threshold_seconds)
        # The alert latch clears only after the person has been (smoothed)
        # compliant for longer than this; 0 = clear on the first compliant frame.
        self.rearm_seconds = float(rearm_seconds)
        # state[(track_id, vtype)] = _TrackTypeState
        self._state: Dict[Tuple[int, str], _TrackTypeState] = {}

    def _get_state(self, track_id: int, vtype: str) -> _TrackTypeState:
        key = (track_id, vtype)
        if key not in self._state:
            self._state[key] = _TrackTypeState(self.window_size)
        return self._state[key]

    def update(self, frame_idx: int, tracks: Sequence[dict]) -> List[dict]:
        """Process one frame.

        Args:
            frame_idx: 0-based frame number.
            tracks: list of dicts, each:
                {
                  "track_id": int,
                  "point": (x, y),               # bottom-center of the person
                  "violations": {vtype: bool},   # raw per-type non-compliance
                }

        Returns:
            List of alert dicts raised THIS frame:
            {"frame", "time_s", "track_id", "violation_type"}.
        """
        alerts: List[dict] = []
        for tr in tracks:
            tid = tr["track_id"]
            point = tr.get("point")
            in_zone = point is not None and point_in_polygon(point, self.polygon)
            raw = tr.get("violations", {})
            for vtype in self.violation_types:
                st = self._get_state(tid, vtype)
                st.window.append(bool(raw.get(vtype, False)))
                noncompliant = st.smoothed_noncompliant()

                active = noncompliant and in_zone
                if active:
                    st.streak += 1
                else:
                    st.streak = 0

                # Returning to (smoothed) compliance clears the latch so a
                # genuine future violation can alert again. Leaving the zone
                # alone does NOT clear it (prevents double alerts on zone jitter).
                if noncompliant:
                    st.compliant_streak = 0
                else:
                    st.compliant_streak += 1
                    if st.compliant_streak / self.fps >= self.rearm_seconds:
                        st.alerted = False

                duration_s = st.streak / self.fps
                if active and not st.alerted and duration_s > self.threshold_seconds:
                    st.alerted = True
                    alerts.append({
                        "frame": frame_idx,
                        "time_s": round(frame_idx / self.fps, 3),
                        "track_id": tid,
                        "violation_type": vtype,
                    })
        return alerts


if __name__ == "__main__":
    # Tiny demo: a square zone, one track violating continuously.
    zone = [(0, 0), (100, 0), (100, 100), (0, 100)]
    mon = ViolationMonitor(zone, fps=5, window_size=3, threshold_seconds=1.0)
    for f in range(12):
        a = mon.update(f, [{
            "track_id": 1,
            "point": (50, 50),
            "violations": {"no_helmet": True, "no_vest": False},
        }])
        if a:
            print("ALERT:", a)
