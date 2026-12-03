"""Monitor v3's extra rule (src/car_follow/monitor_v3.py): the ray residual, the neighbour separation, and the
tick-by-tick rule on a synthetic flight (causal: a record cut short gives the same alarms up to the cut)."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.car_follow import monitor_v3 as v3, signals  # noqa: E402

DRONE = np.array([0.0, 0.0, 15.0])
YAW, PITCH = 0.0, -45.0


def box_at(point, half=20.0):
    """A box whose bottom centre is the projection of a world point."""
    u, v = signals.project(point, DRONE, YAW, PITCH)
    return np.array([u - half, v - 2 * half, u + half, v])


def synthetic(n=400, lock=10, slide_from=300, slide_m=2.0, neighbour_gap=5.5):
    """A target 15 m ahead under the drone's camera; from slide_from on the estimate slides slide_m forward while the
    box stays; a neighbour track neighbour_gap ahead of the target."""
    car = np.array([15.0, 0.0, 0.0])
    rec = {k: [] for k in ("box", "est_pos", "target_score", "log_position", "log_yaw", "log_pitch", "track_id")}
    trk = {k: [] for k in ("trk_tick", "trk_id", "trk_pos", "trk_vel", "trk_hits")}
    for k in range(n):
        est = car.copy()
        if k >= slide_from:
            est[0] += slide_m * min(1.0, (k - slide_from) / 10.0)
        rec["box"].append(box_at(car))
        rec["est_pos"].append(est)
        rec["target_score"].append(0.8)
        rec["log_position"].append(DRONE)
        rec["log_yaw"].append(YAW)
        rec["log_pitch"].append(PITCH)
        rec["track_id"].append(1)
        for tid, pos in ((1, est), (2, car + [neighbour_gap, 0.0, 0.0])):
            trk["trk_tick"].append(k)
            trk["trk_id"].append(tid)
            trk["trk_pos"].append(pos)
            trk["trk_vel"].append([0.0, 0.0])
            trk["trk_hits"].append(k + 1)
    out = {k: np.asarray(v) for k, v in {**rec, **trk}.items()}
    out["track_id"] = out["track_id"].astype(int)
    return out, lock


class TestPieces(unittest.TestCase):
    def test_residual_zero_on_the_ray_and_grows_off_it(self):
        car = np.array([15.0, 0.0, 0.0])
        b = box_at(car)
        self.assertLess(v3.ray_residual(b, car, DRONE, YAW, PITCH), 1e-6)
        self.assertAlmostEqual(v3.ray_residual(b, car + [2.0, 0, 0], DRONE, YAW, PITCH), 2.0, places=3)

    def test_neighbour_sep_skips_young_tracks(self):
        ids = np.array([1, 2, 3])
        pos = np.array([[0, 0, 0], [1.0, 0, 0], [5.0, 0, 0]])
        self.assertAlmostEqual(v3.neighbour_sep(1, ids, pos, np.array([30, 5, 30])), 5.0)
        self.assertAlmostEqual(v3.neighbour_sep(1, ids, pos, np.array([30, 30, 30])), 1.0)
        self.assertTrue(math.isnan(v3.neighbour_sep(-1, ids, pos, np.array([30, 30, 30]))))


class TestRule(unittest.TestCase):
    def test_slide_towards_neighbour_alarms_steady_does_not(self):
        rec, lock = synthetic(neighbour_gap=4.0)
        alarm, ex = v3.extra_alarm(rec, lock)
        self.assertFalse(alarm[:300].any())
        self.assertTrue(alarm[300:].any())
        steady, _ = v3.extra_alarm(synthetic(slide_m=0.0, neighbour_gap=4.0)[0], lock)
        self.assertFalse(steady.any())
        far, _ = v3.extra_alarm(synthetic(neighbour_gap=9.0)[0], lock)
        self.assertFalse(far.any())

    def test_causal(self):
        rec, lock = synthetic(neighbour_gap=4.0)
        full, _ = v3.extra_alarm(rec, lock)
        for upto in (150, 305, 330):
            cut = signals.cut(rec, upto)
            part, _ = v3.extra_alarm(cut, lock)
            np.testing.assert_array_equal(part, full[:upto + 1])

    def test_no_lock_no_alarm(self):
        rec, _ = synthetic()
        alarm, _ = v3.extra_alarm(rec, None)
        self.assertFalse(alarm.any())


if __name__ == "__main__":
    unittest.main()
