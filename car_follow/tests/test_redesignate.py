"""Re-designation after a first-pick alarm (src/car_follow/redesignate.py) on synthetic scenes with a stand-in VLM. No
simulator, no model."""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.car_follow import redesignate as rdm, vlm  # noqa: E402
from src.car_follow.colour_check import DEFAULT_RULE  # noqa: E402
from src.car_follow.tracker import Detection  # noqa: E402

BLUE, RED, NAVY = (40, 60, 200), (200, 30, 30), (30, 45, 170)


def scene(cars, size=(120, 300)):
    """A grey road with flat-coloured cars: cars = [(rgb, box)]."""
    img = np.empty((*size, 3), np.uint8)
    img[:] = (110, 110, 110)
    for rgb, (x0, y0, x1, y1) in cars:
        img[y0:y1, x0:x1] = rgb
    return img


def fake_pick(top):
    """A VLM stand-in that answers `top` and records the boxes it was shown."""
    seen = {}

    def pick(model, bgr, boxes, sentence, permutations=3, prompt="v1", seed=0):
        seen["boxes"], seen["seed"] = list(boxes), seed
        probs = np.full(len(boxes), 0.1 / max(1, len(boxes) - 1))
        probs[top] = 0.9
        return vlm.Pick(top=top, probs=probs, margin=0.8, log_ratio=2.2, agreement=1.0, seconds=0.5)
    return pick, seen


class TestRedesignate(unittest.TestCase):
    def make(self, family="blue"):
        return rdm.Redesignate(model=None, sentence="follow the blue sedan furthest ahead", seed=10, threshold=1.0,
                               family=family, colour_rule=DEFAULT_RULE, dt=0.05)

    def test_vlm_sees_only_compatible_colours(self):
        boxes = [(10, 20, 60, 60), (100, 20, 150, 60), (200, 20, 250, 60)]
        rgb = scene([(RED, boxes[0]), (BLUE, boxes[1]), (NAVY, boxes[2])])
        dets = [Detection(b, 0.9, np.array([i, 0.0, 0.0])) for i, b in enumerate(boxes)]
        rd = self.make()
        pick, seen = fake_pick(1)
        with mock.patch.object(rdm.vlm, "pick", pick):
            got = rd.start(40, rgb, rgb[:, :, ::-1], dets)
        self.assertEqual([tuple(b) for b in seen["boxes"]], [boxes[1], boxes[2]])   # the red car is left out
        self.assertIs(got, dets[2])
        self.assertEqual(seen["seed"], 10 + rdm.SEED_SHIFT)
        a = rd.attempt
        self.assertEqual((a.candidates, a.compatible, a.outcome, a.lock_tick), (3, 2, "locked", 40))
        self.assertEqual(a.release_tick, 40 + 25)    # the pick's time budget, 1.25 s at 20 Hz

    def test_one_compatible_car_is_taken_without_asking(self):
        boxes = [(10, 20, 60, 60), (100, 20, 150, 60)]
        rgb = scene([(RED, boxes[0]), (BLUE, boxes[1])])
        dets = [Detection(b, 0.9, np.zeros(3)) for b in boxes]
        rd = self.make()
        with mock.patch.object(rdm.vlm, "pick", side_effect=AssertionError("VLM asked")):
            got = rd.start(30, rgb, rgb[:, :, ::-1], dets)
        self.assertIs(got, dets[1])

    def test_no_compatible_car_fails(self):
        boxes = [(10, 20, 60, 60)]
        rgb = scene([(RED, boxes[0])])
        rd = self.make()
        self.assertIsNone(rd.start(30, rgb, rgb[:, :, ::-1], [Detection(boxes[0], 0.9, np.zeros(3))]))
        self.assertEqual(rd.state, "failed")

    def test_car_without_position_is_carried_until_it_has_one(self):
        boxes = [(10, 20, 60, 60), (100, 20, 150, 60)]
        rgb = scene([(RED, boxes[0]), (BLUE, boxes[1])])
        rd = self.make()
        self.assertIsNone(rd.start(30, rgb, rgb[:, :, ::-1], [Detection(boxes[0], 0.9, np.zeros(3)),
                                                               Detection(boxes[1], 0.9, None)]))
        self.assertEqual(rd.state, "handoff")
        later = Detection((102, 21, 152, 61), 0.9, np.ones(3))
        self.assertIs(rd.step(31, [later]), later)
        self.assertEqual((rd.state, rd.attempt.lock_tick, rd.attempt.release_tick), ("locked", 31, 55))

    def test_low_score_boxes_are_not_candidates(self):
        boxes = [(10, 20, 60, 60), (100, 20, 150, 60)]
        rgb = scene([(BLUE, boxes[0]), (BLUE, boxes[1])])
        dets = [Detection(boxes[0], 0.9, np.zeros(3)), Detection(boxes[1], 0.1, np.zeros(3))]
        rd = self.make()
        with mock.patch.object(rdm.vlm, "pick", side_effect=AssertionError("VLM asked")):
            self.assertIs(rd.start(30, rgb, rgb[:, :, ::-1], dets), dets[0])
        self.assertEqual(rd.attempt.candidates, 1)


if __name__ == "__main__":
    unittest.main()
