"""
associate.py  —  Deliverable 1, Task 3 (PPE-to-person association).

Given the detected boxes for ONE frame — persons plus PPE items
(helmet, no_helmet, vest, no_vest) — decide, for each person, whether they
are wearing a helmet and a vest.

Rule (as specified):
  * A PPE box is assigned to the person with the highest *containment*,
    defined as (intersection area) / (PPE box area).
  * A helmet / no_helmet box must sit in the UPPER part of the person box to
    count (configurable fraction of the person's height from the top).
  * Each PPE box is assigned to AT MOST ONE person, so two overlapping
    workers never share the same item.
  * Output per person: helmet status, vest status, each one of
    'helmet'/'no_helmet'/'unknown' (and matching has_helmet / has_vest).

All thresholds are parameters. No model, no training — pure geometry.

Compatible with Python 3.11+ (stdlib + typing only).
"""

from typing import Dict, List, Optional, Sequence, Tuple

Box = Sequence[float]  # (x1, y1, x2, y2)

HEAD_CLASSES = ("helmet", "no_helmet")
VEST_CLASSES = ("vest", "no_vest")


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def _area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _intersection_area(a: Box, b: Box) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def containment(ppe_box: Box, person_box: Box) -> float:
    """Fraction of the PPE box that lies inside the person box (0..1)."""
    pa = _area(ppe_box)
    if pa <= 0:
        return 0.0
    return _intersection_area(ppe_box, person_box) / pa


def _in_upper_part(ppe_box: Box, person_box: Box, head_region_frac: float) -> bool:
    """True if the PPE box's vertical centre is within the top fraction of
    the person box's height (used only for helmet / no_helmet)."""
    py1, py2 = person_box[1], person_box[3]
    height = py2 - py1
    if height <= 0:
        return False
    ppe_center_y = 0.5 * (ppe_box[1] + ppe_box[3])
    cutoff = py1 + head_region_frac * height
    return ppe_center_y <= cutoff


# --------------------------------------------------------------------------- #
# Association
# --------------------------------------------------------------------------- #
def _best_person_for_ppe(
    ppe_class: str,
    ppe_box: Box,
    persons: Sequence[Box],
    min_containment: float,
    head_region_frac: float,
) -> Tuple[Optional[int], float]:
    """Return (person_index, containment) of the single best eligible person,
    or (None, 0.0) if the PPE box cannot be assigned to anyone."""
    best_idx: Optional[int] = None
    best_cont = 0.0
    is_head = ppe_class in HEAD_CLASSES
    for idx, person in enumerate(persons):
        cont = containment(ppe_box, person)
        if cont < min_containment:
            continue
        if is_head and not _in_upper_part(ppe_box, person, head_region_frac):
            continue
        if cont > best_cont:
            best_cont = cont
            best_idx = idx
    return best_idx, best_cont


def associate_frame(
    persons: Sequence[Box],
    ppe_by_class: Dict[str, Sequence[Box]],
    min_containment: float = 0.5,
    head_region_frac: float = 0.5,
) -> List[dict]:
    """Associate PPE boxes to persons for one frame.

    Args:
        persons: list of person boxes (x1, y1, x2, y2).
        ppe_by_class: dict mapping 'helmet'/'no_helmet'/'vest'/'no_vest'
            to a list of boxes.
        min_containment: minimum (intersection / ppe_area) to allow assignment.
        head_region_frac: helmet/no_helmet must have its centre within this
            top fraction of the person's height.

    Returns:
        One dict per person (same order as `persons`) with keys:
        person_index, person_box, helmet, vest, has_helmet, has_vest.
    """
    # 1) Assign every PPE box to its single best person.
    #    assignments[person_idx] = list of (class, box, containment)
    assignments: Dict[int, List[Tuple[str, Box, float]]] = {
        i: [] for i in range(len(persons))
    }
    for ppe_class, boxes in ppe_by_class.items():
        for box in boxes:
            idx, cont = _best_person_for_ppe(
                ppe_class, box, persons, min_containment, head_region_frac
            )
            if idx is not None:
                assignments[idx].append((ppe_class, box, cont))

    # 2) Resolve each person's helmet and vest status.
    results: List[dict] = []
    for idx, person in enumerate(persons):
        helmet_status = _resolve_group(assignments[idx], HEAD_CLASSES)
        vest_status = _resolve_group(assignments[idx], VEST_CLASSES)
        results.append({
            "person_index": idx,
            "person_box": tuple(person),
            "helmet": helmet_status,
            "vest": vest_status,
            "has_helmet": _to_bool(helmet_status, "helmet", "no_helmet"),
            "has_vest": _to_bool(vest_status, "vest", "no_vest"),
        })
    return results


def _resolve_group(
    assigned: List[Tuple[str, Box, float]],
    group: Tuple[str, str],
) -> str:
    """From the PPE items assigned to one person, pick the status for a group
    (head or vest). If both the positive and negative class were assigned,
    the one with the higher containment wins. 'unknown' if none assigned."""
    candidates = [(cls, cont) for (cls, _b, cont) in assigned if cls in group]
    if not candidates:
        return "unknown"
    candidates.sort(key=lambda t: t[1], reverse=True)
    return candidates[0][0]


def _to_bool(status: str, positive: str, negative: str) -> Optional[bool]:
    if status == positive:
        return True
    if status == negative:
        return False
    return None


if __name__ == "__main__":
    # Tiny demo: one worker with a helmet and a vest.
    persons = [(100, 100, 200, 400)]
    ppe = {
        "helmet": [(130, 110, 170, 150)],   # top of the person box
        "no_helmet": [],
        "vest": [(110, 220, 190, 320)],     # torso
        "no_vest": [],
    }
    for r in associate_frame(persons, ppe):
        print(r)
