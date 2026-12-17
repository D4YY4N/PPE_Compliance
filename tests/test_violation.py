"""
Unit tests for src/violation.py — simulated frame sequences incl. flicker.
Run:  python -m unittest tests.test_violation -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from violation import (  # noqa: E402
    ViolationMonitor, point_in_polygon, bottom_center,
    raw_violations_from_status,
)

SQUARE = [(0, 0), (100, 0), (100, 100), (0, 100)]
INSIDE = (50, 50)
OUTSIDE = (200, 200)


def run_sequence(mon, points, raw_list, vtype="no_helmet"):
    """Feed a sequence; return the list of alerts raised across all frames."""
    all_alerts = []
    for f, (pt, raw) in enumerate(zip(points, raw_list)):
        alerts = mon.update(f, [{
            "track_id": 1, "point": pt, "violations": {vtype: raw},
        }])
        all_alerts.extend(alerts)
    return all_alerts


class TestGeometry(unittest.TestCase):
    def test_point_in_polygon(self):
        self.assertTrue(point_in_polygon(INSIDE, SQUARE))
        self.assertFalse(point_in_polygon(OUTSIDE, SQUARE))

    def test_bottom_center(self):
        self.assertEqual(bottom_center((10, 20, 30, 80)), (20.0, 80))

    def test_status_mapping(self):
        self.assertEqual(
            raw_violations_from_status(False, True),
            {"no_helmet": True, "no_vest": False})
        # Unknown -> not a violation
        self.assertEqual(
            raw_violations_from_status(None, None),
            {"no_helmet": False, "no_vest": False})


class TestSustainedViolation(unittest.TestCase):
    def test_single_alert_after_threshold(self):
        # fps=5, threshold=1s -> need streak > 5 frames (alert on 6th).
        mon = ViolationMonitor(SQUARE, fps=5, window_size=1, threshold_seconds=1.0)
        alerts = run_sequence(mon, [INSIDE] * 10, [True] * 10)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["track_id"], 1)
        self.assertEqual(alerts[0]["violation_type"], "no_helmet")
        self.assertEqual(alerts[0]["frame"], 5)   # 6th frame (0-based index 5)


class TestShortViolation(unittest.TestCase):
    def test_no_alert_below_threshold(self):
        # Only 4 violating frames, then compliant -> never exceeds 5-frame need.
        mon = ViolationMonitor(SQUARE, fps=5, window_size=1, threshold_seconds=1.0)
        raw = [True, True, True, True, False, False]
        alerts = run_sequence(mon, [INSIDE] * 6, raw)
        self.assertEqual(len(alerts), 0)


class TestOutsideZone(unittest.TestCase):
    def test_no_alert_outside_polygon(self):
        mon = ViolationMonitor(SQUARE, fps=5, window_size=1, threshold_seconds=1.0)
        alerts = run_sequence(mon, [OUTSIDE] * 10, [True] * 10)
        self.assertEqual(len(alerts), 0)


class TestFlicker(unittest.TestCase):
    def test_flicker_still_one_alert(self):
        # Majority non-compliant with single-frame compliant blips.
        mon = ViolationMonitor(SQUARE, fps=5, window_size=5, threshold_seconds=1.0)
        raw = [True, True, False, True, True,
               True, False, True, True, True,
               True, True, False, True, True]
        alerts = run_sequence(mon, [INSIDE] * len(raw), raw)
        self.assertEqual(len(alerts), 1)

    def test_minority_violation_no_alert(self):
        # Mostly compliant with occasional violation blips -> majority says OK.
        mon = ViolationMonitor(SQUARE, fps=5, window_size=5, threshold_seconds=1.0)
        raw = [False, False, True, False, False,
               False, True, False, False, False,
               False, False, True, False, False]
        alerts = run_sequence(mon, [INSIDE] * len(raw), raw)
        self.assertEqual(len(alerts), 0)


class TestReAlertAfterCompliance(unittest.TestCase):
    def test_second_alert_after_returning_to_compliance(self):
        mon = ViolationMonitor(SQUARE, fps=5, window_size=1, threshold_seconds=1.0)
        # 8 violating frames (one alert), 4 compliant (clears latch),
        # 8 violating again (second alert).
        raw = [True] * 8 + [False] * 4 + [True] * 8
        alerts = run_sequence(mon, [INSIDE] * len(raw), raw)
        self.assertEqual(len(alerts), 2)

    def test_short_compliance_flicker_does_not_re_alert_with_rearm(self):
        # rearm 2 s at 5 fps = 10 compliant frames needed; 4 is only a flicker.
        mon = ViolationMonitor(SQUARE, fps=5, window_size=1, threshold_seconds=1.0,
                               rearm_seconds=2.0)
        raw = [True] * 8 + [False] * 4 + [True] * 8
        alerts = run_sequence(mon, [INSIDE] * len(raw), raw)
        self.assertEqual(len(alerts), 1)

    def test_long_compliance_re_arms(self):
        mon = ViolationMonitor(SQUARE, fps=5, window_size=1, threshold_seconds=1.0,
                               rearm_seconds=2.0)
        raw = [True] * 8 + [False] * 10 + [True] * 8
        alerts = run_sequence(mon, [INSIDE] * len(raw), raw)
        self.assertEqual(len(alerts), 2)


class TestZoneJitterNoDoubleAlert(unittest.TestCase):
    def test_leaving_zone_briefly_does_not_re_alert(self):
        # Alert once, then one frame outside the zone (still non-compliant),
        # then back inside: must NOT produce a second alert.
        mon = ViolationMonitor(SQUARE, fps=5, window_size=1, threshold_seconds=1.0)
        points = [INSIDE] * 8 + [OUTSIDE] + [INSIDE] * 8
        raw = [True] * len(points)   # never compliant -> latch never clears
        alerts = run_sequence(mon, points, raw)
        self.assertEqual(len(alerts), 1)


class TestTwoViolationTypes(unittest.TestCase):
    def test_helmet_and_vest_alert_independently(self):
        mon = ViolationMonitor(SQUARE, fps=5, window_size=1, threshold_seconds=1.0)
        all_alerts = []
        for f in range(10):
            all_alerts.extend(mon.update(f, [{
                "track_id": 7, "point": INSIDE,
                "violations": {"no_helmet": True, "no_vest": True},
            }]))
        types = sorted(a["violation_type"] for a in all_alerts)
        self.assertEqual(types, ["no_helmet", "no_vest"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
