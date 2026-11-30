"""Layer 1 colour match (src/car_follow/colour_check.py) and the H1 statistics (scripts/failure_map.py) on synthetic
values. No simulator, no saved scenes."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.car_follow import colour_check as cc  # noqa: E402

RULE = {"centre_frac": 0.9, "light_pct": 50, "chroma_min": 5.5, "light_black": 55.0, "light_white": 56.0}


def scene(car_rgb, road_rgb=(110, 110, 110), size=(60, 100), box=(30, 15, 70, 45)):
    """A road image with one flat-coloured car filling `box`."""
    img = np.empty((*size, 3), np.uint8)
    img[:] = road_rgb
    x0, y0, x1, y1 = box
    img[y0:y1, x0:x1] = car_rgb
    return img, box


class TestLab(unittest.TestCase):
    def test_known_values(self):
        lab = cc.srgb_to_lab(np.array([[255, 255, 255], [0, 0, 0], [255, 0, 0]], np.uint8))
        np.testing.assert_allclose(lab[0], [100.0, 0.0, 0.0], atol=0.05)
        np.testing.assert_allclose(lab[1], [0.0, 0.0, 0.0], atol=0.05)
        np.testing.assert_allclose(lab[2], [53.24, 80.09, 67.20], atol=0.1)

    def test_hue_family_matches_sentence_table(self):
        self.assertEqual(cc.hue_family(350.0), "red")
        self.assertEqual(cc.hue_family(10.0), "red")
        self.assertEqual(cc.hue_family(30.0), "orange")
        self.assertEqual(cc.hue_family(220.0), "blue")
        self.assertEqual(cc.hue_family(300.0), "purple")


class TestRule(unittest.TestCase):
    def check(self, rgb, family):
        img, box = scene(rgb)
        f = cc.box_features(img, box, RULE)
        self.assertEqual(cc.family(f, RULE), family)
        self.assertLess(cc.mismatch(f, family, RULE), 0.5)
        return f

    def test_families(self):
        self.check((200, 30, 30), "red")
        self.check((40, 60, 200), "blue")
        self.check((240, 240, 240), "white")
        self.check((20, 20, 22), "black")

    def test_mismatch_is_high_for_another_family(self):
        img, box = scene((40, 60, 200))
        f = cc.box_features(img, box, RULE)
        self.assertGreater(cc.mismatch(f, "black", RULE), 0.5)
        self.assertGreater(cc.mismatch(f, "red", RULE), 0.5)

    def test_centre_ignores_the_road_at_the_edges(self):
        img, box = scene((200, 30, 30), box=(30, 15, 70, 45))
        wide = (28, 13, 72, 47)   # 2 px of road around the car
        self.assertEqual(cc.family(cc.box_features(img, wide, RULE), RULE), "red")

    def test_probabilities_sum_to_one(self):
        for rgb in ((200, 30, 30), (128, 128, 128), (10, 10, 10)):
            img, box = scene(rgb)
            p = cc.family_probs(cc.box_features(img, box, RULE), RULE)
            self.assertAlmostEqual(sum(p.values()), 1.0, places=9)

    def test_too_small_box_cannot_tell(self):
        img, _ = scene((200, 30, 30))
        f = cc.box_features(img, (30, 15, 33, 18), RULE)
        self.assertIsNone(f)
        p = cc.family_probs(f, RULE)
        self.assertAlmostEqual(p["red"], 1.0 / 9)


class TestCentroid(unittest.TestCase):
    def test_fit_and_classify(self):
        vecs, fams = [], []
        for rgb, fam in (((200, 30, 30), "red"), ((40, 60, 200), "blue"), ((20, 20, 22), "black")):
            for shade in (0.9, 1.0, 1.1):
                img, box = scene(tuple(min(255, int(c * shade)) for c in rgb))
                vecs.append(cc.box_features(img, box, RULE)["vector"])
                fams.append(fam)
        model = cc.fit_centroids(vecs, fams, RULE)
        img, box = scene((190, 40, 35))
        self.assertEqual(cc.family(cc.box_features(img, box, model), model), "red")
        self.assertAlmostEqual(sum(cc.family_probs(cc.box_features(img, box, model), model).values()), 1.0)


class TestStatistics(unittest.TestCase):
    def setUp(self):
        from scripts.failure_map import auroc, fisher_greater
        self.auroc, self.fisher = auroc, fisher_greater

    def test_fisher(self):
        self.assertAlmostEqual(self.fisher(3, 1, 1, 3), 17 / 70)
        self.assertAlmostEqual(self.fisher(0, 4, 4, 0), 1.0)
        self.assertAlmostEqual(self.fisher(4, 0, 0, 4), 1 / 70)

    def test_auroc(self):
        self.assertEqual(self.auroc([2, 3], [0, 1]), 1.0)
        self.assertEqual(self.auroc([1], [1]), 0.5)
        self.assertEqual(self.auroc([np.nan], [0]), 0.0)   # NaN is the lowest value
        self.assertAlmostEqual(self.auroc([1, 1, 2], [1, 0]), 5 / 6)


if __name__ == "__main__":
    unittest.main()
