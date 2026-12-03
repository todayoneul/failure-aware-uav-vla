"""Monitor v2 (src/car_follow/monitor_v2.py) and its in-flight form (live_monitor.LiveMonitor with a version 2 rule):
compatible colour families and the type confirmed after the alarm. Synthetic values only."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.car_follow import monitor_v2 as v2  # noqa: E402
from src.car_follow.colour_check import DEFAULT_RULE  # noqa: E402

SILVER = {"light": 70.0, "chroma": 2.0, "hue": None}      # a grey car rendered silver: the rule says white
DARK = {"light": 30.0, "chroma": 2.0, "hue": None}
BLUE = {"light": 40.0, "chroma": 40.0, "hue": 220.0}


class TestCompat(unittest.TestCase):
    def test_grey_sentence_accepts_achromatic_boxes(self):
        self.assertLess(v2.mismatch_compat(SILVER, "gray", DEFAULT_RULE), 0.1)
        self.assertLess(v2.mismatch_compat(DARK, "gray", DEFAULT_RULE), 0.1)
        self.assertGreater(v2.mismatch_compat(BLUE, "gray", DEFAULT_RULE), 0.9)

    def test_other_families_unchanged(self):
        self.assertGreater(v2.mismatch_compat(DARK, "white", DEFAULT_RULE), 0.5)
        self.assertGreater(v2.mismatch_compat(BLUE, "black", DEFAULT_RULE), 0.9)
        self.assertTrue(np.isnan(v2.mismatch_compat(None, "black", DEFAULT_RULE)))


class TestConfirm(unittest.TestCase):
    def test_box_gone_is_loss_box_kept_is_silent(self):
        n, a = 100, 20
        gone = np.r_[np.ones(a + 2, bool), np.zeros(n - a - 2, bool)]
        kept = np.ones(n, bool)
        self.assertEqual(v2.confirm("silent", a, gone, None, 0.9), "loss")
        self.assertEqual(v2.confirm("loss", a, kept, None, 0.9), "silent")
        self.assertEqual(v2.confirm("silent", a, kept, None, 0.9), "silent")
        geo = np.zeros(n)
        geo[a + 5] = 1.0
        self.assertEqual(v2.confirm("loss", a, gone, geo, 0.9), "loss_view")
        self.assertEqual(v2.confirm("first_pick", a, gone, None, 0.9), "first_pick")


if __name__ == "__main__":
    unittest.main()
