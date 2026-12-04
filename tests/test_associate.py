"""
Unit tests for src/associate.py — hand-made boxes, no model needed.
Run:  python -m unittest tests.test_associate -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from associate import associate_frame, containment  # noqa: E402


class TestContainment(unittest.TestCase):
    def test_fully_inside(self):
        # PPE fully inside the person -> containment 1.0
        self.assertAlmostEqual(
            containment((10, 10, 20, 20), (0, 0, 100, 100)), 1.0)

    def test_half_inside(self):
        # Half of the PPE box overlaps the person -> 0.5
        self.assertAlmostEqual(
            containment((0, 0, 20, 10), (10, 0, 100, 100)), 0.5)


class TestOneWorker(unittest.TestCase):
    def test_helmet_and_vest(self):
        persons = [(100, 100, 200, 400)]
        ppe = {
            "helmet": [(130, 110, 170, 150)],   # upper part
            "no_helmet": [],
            "vest": [(110, 230, 190, 330)],     # torso
            "no_vest": [],
        }
        res = associate_frame(persons, ppe)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["helmet"], "helmet")
        self.assertEqual(res[0]["vest"], "vest")
        self.assertTrue(res[0]["has_helmet"])
        self.assertTrue(res[0]["has_vest"])


class TestNoPPE(unittest.TestCase):
    def test_person_only(self):
        persons = [(100, 100, 200, 400)]
        ppe = {"helmet": [], "no_helmet": [], "vest": [], "no_vest": []}
        res = associate_frame(persons, ppe)
        self.assertEqual(res[0]["helmet"], "unknown")
        self.assertEqual(res[0]["vest"], "unknown")
        self.assertIsNone(res[0]["has_helmet"])
        self.assertIsNone(res[0]["has_vest"])


class TestTwoOverlappingWorkers(unittest.TestCase):
    def test_no_sharing(self):
        # Two workers side by side, slightly overlapping. Each has own helmet
        # clearly over their own head; vests over their own torso.
        personA = (100, 100, 200, 400)
        personB = (180, 100, 280, 400)   # overlaps A in x 180..200
        persons = [personA, personB]
        ppe = {
            "helmet": [(120, 105, 160, 145),   # over A's head
                       (210, 105, 250, 145)],  # over B's head
            "no_helmet": [],
            "vest": [(110, 230, 170, 330),     # A torso
                     (200, 230, 260, 330)],    # B torso
            "no_vest": [],
        }
        res = associate_frame(persons, ppe)
        # A gets the left helmet/vest, B gets the right ones; nobody shares.
        self.assertTrue(res[0]["has_helmet"])
        self.assertTrue(res[0]["has_vest"])
        self.assertTrue(res[1]["has_helmet"])
        self.assertTrue(res[1]["has_vest"])

    def test_no_vest_detected_for_one(self):
        personA = (100, 100, 200, 400)
        personB = (180, 100, 280, 400)
        persons = [personA, personB]
        ppe = {
            "helmet": [(120, 105, 160, 145)],   # only A has a helmet
            "no_helmet": [(210, 105, 250, 145)],  # B explicitly bare-headed
            "vest": [(110, 230, 170, 330)],     # only A has vest
            "no_vest": [(200, 230, 260, 330)],  # B explicitly no vest
        }
        res = associate_frame(persons, ppe)
        self.assertEqual(res[0]["helmet"], "helmet")
        self.assertEqual(res[0]["vest"], "vest")
        self.assertEqual(res[1]["helmet"], "no_helmet")
        self.assertEqual(res[1]["vest"], "no_vest")


class TestHelmetBetweenTwoPeople(unittest.TestCase):
    def test_goes_to_higher_containment(self):
        # One helmet box overlaps both heads but sits mostly over person A.
        personA = (100, 100, 200, 400)
        personB = (160, 100, 260, 400)
        persons = [personA, personB]
        # Helmet box 120..175: inside A for x 120..175 (55 wide),
        # inside B for x 160..175 (15 wide) -> higher containment for A.
        ppe = {
            "helmet": [(120, 105, 175, 145)],
            "no_helmet": [],
            "vest": [],
            "no_vest": [],
        }
        res = associate_frame(persons, ppe)
        self.assertTrue(res[0]["has_helmet"])          # A gets it
        self.assertEqual(res[1]["helmet"], "unknown")  # B does not share it

    def test_helmet_in_lower_body_is_rejected(self):
        # A helmet-class box low on the body (e.g. held in hand) must NOT be
        # accepted as a worn helmet because it is not in the upper region.
        persons = [(100, 100, 200, 400)]
        ppe = {
            "helmet": [(130, 330, 170, 370)],   # near the feet
            "no_helmet": [], "vest": [], "no_vest": [],
        }
        res = associate_frame(persons, ppe, head_region_frac=0.4)
        self.assertEqual(res[0]["helmet"], "unknown")


if __name__ == "__main__":
    unittest.main(verbosity=2)
