"""
Unit tests for src/build_dataset.py derivation geometry (hand-made boxes).
Run:  python -m unittest tests.test_build_dataset -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from build_dataset import (  # noqa: E402
    derive_boxes, containment, synth_torso,
    O_PERSON, O_HELMET, O_NOHELMET, O_VEST, O_NOVEST,
    SRC_PERSON, SRC_HELMET, SRC_HEAD, SRC_VEST,
)


def classes_of(out_rows):
    return sorted(r[0] for r in out_rows)


class TestContainment(unittest.TestCase):
    def test_full_and_none(self):
        a = (0.5, 0.5, 0.2, 0.2)          # small box
        big = (0.5, 0.5, 1.0, 1.0)        # whole frame
        self.assertAlmostEqual(containment(a, big), 1.0)
        far = (0.9, 0.9, 0.05, 0.05)
        self.assertAlmostEqual(containment(a, far), 0.0)


class TestHelmetCoversHead(unittest.TestCase):
    def test_head_with_helmet_is_not_no_helmet(self):
        # head and helmet at the same spot -> helmet covers head -> NO no_helmet
        rows = [
            (SRC_PERSON, 0.5, 0.5, 0.3, 0.8),
            (SRC_HEAD, 0.5, 0.2, 0.1, 0.1),
            (SRC_HELMET, 0.5, 0.2, 0.12, 0.12),
            (SRC_VEST, 0.5, 0.45, 0.2, 0.2),
        ]
        out, c = derive_boxes(rows)
        self.assertEqual(c["no_helmet"], 0)
        self.assertEqual(c["head_with_helmet_dropped"], 1)
        self.assertEqual(c["helmet"], 1)
        self.assertNotIn(O_NOHELMET, classes_of(out))

    def test_bare_head_becomes_no_helmet(self):
        rows = [
            (SRC_PERSON, 0.5, 0.5, 0.3, 0.8),
            (SRC_HEAD, 0.5, 0.2, 0.1, 0.1),      # no helmet anywhere
        ]
        out, c = derive_boxes(rows)
        self.assertEqual(c["no_helmet"], 1)
        self.assertIn(O_NOHELMET, classes_of(out))


class TestVestOverlap(unittest.TestCase):
    def test_person_with_vest_no_no_vest(self):
        rows = [
            (SRC_PERSON, 0.5, 0.5, 0.3, 0.8),
            (SRC_VEST, 0.5, 0.45, 0.2, 0.3),     # vest sits inside the person
        ]
        out, c = derive_boxes(rows)
        self.assertEqual(c["no_vest"], 0)
        self.assertEqual(c["person_with_vest"], 1)
        self.assertEqual(c["vest"], 1)
        self.assertNotIn(O_NOVEST, classes_of(out))

    def test_person_without_vest_gets_no_vest(self):
        rows = [(SRC_PERSON, 0.5, 0.5, 0.3, 0.8)]   # no vest at all
        out, c = derive_boxes(rows)
        self.assertEqual(c["no_vest"], 1)
        self.assertIn(O_NOVEST, classes_of(out))

    def test_vest_on_other_person_not_shared(self):
        # vest sits on person A; person B (far away) still gets no_vest
        rows = [
            (SRC_PERSON, 0.2, 0.5, 0.2, 0.8),       # A
            (SRC_PERSON, 0.8, 0.5, 0.2, 0.8),       # B
            (SRC_VEST, 0.2, 0.45, 0.15, 0.25),      # vest on A only
        ]
        out, c = derive_boxes(rows)
        self.assertEqual(c["no_vest"], 1)            # only B
        self.assertEqual(c["person_with_vest"], 1)   # only A


class TestTorsoSynthesis(unittest.TestCase):
    def test_torso_is_upper_and_narrower(self):
        person = (0.5, 0.5, 0.4, 0.8)               # spans y 0.1..0.9
        torso = synth_torso(person)
        tcx, tcy, tw, th = torso
        # torso is centered horizontally, narrower than the person
        self.assertAlmostEqual(tcx, 0.5, places=5)
        self.assertLess(tw, 0.4)
        # torso sits in the upper half of the person (center above mid)
        self.assertLess(tcy, 0.5)
        self.assertGreater(th, 0.0)


class TestTinyPersonSkip(unittest.TestCase):
    def test_tiny_person_no_no_vest(self):
        # person height 0.05 (< default 0.12) -> skipped, no no_vest
        rows = [(SRC_PERSON, 0.5, 0.5, 0.03, 0.05)]
        out, c = derive_boxes(rows)
        self.assertEqual(c["no_vest"], 0)
        self.assertEqual(c["person_too_small_skipped"], 1)
        self.assertNotIn(O_NOVEST, classes_of(out))

    def test_threshold_is_parameter(self):
        rows = [(SRC_PERSON, 0.5, 0.5, 0.03, 0.05)]
        out, c = derive_boxes(rows, min_person_height=0.01)   # lower bar
        self.assertEqual(c["no_vest"], 1)


class TestDirectMaps(unittest.TestCase):
    def test_direct_classes(self):
        rows = [
            (SRC_PERSON, 0.5, 0.5, 0.3, 0.8),
            (SRC_HELMET, 0.5, 0.2, 0.1, 0.1),
            (SRC_VEST, 0.5, 0.45, 0.2, 0.2),
            (1, 0.1, 0.1, 0.05, 0.05),               # SH17 'ear' -> dropped
        ]
        out, c = derive_boxes(rows)
        self.assertEqual(c["person"], 1)
        self.assertEqual(c["helmet"], 1)
        self.assertEqual(c["vest"], 1)
        # 'ear' dropped: only person/helmet/vest (+ no_helmet none; no_vest 0 since vested)
        self.assertEqual(c["no_vest"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
