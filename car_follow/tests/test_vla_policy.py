"""Unit tests for End-to-End VLA policy math and behavioral evaluation (no simulator, no GPU)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.car_follow import drone, vla_eval, vla_policy as vp


class TestVLAPolicyMath(unittest.TestCase):
    def test_body_world_action_roundtrip(self):
        for yaw in (-150.0, -45.0, 0.0, 72.0, 175.0):
            cmd = drone.Command(np.array([8.5, -3.2, 1.4]), drone.wrap(yaw + 12.0), -28.0)
            norm = vp.world_to_body_action(cmd, yaw, -35.0)
            self.assertTrue((np.abs(norm) <= 1.0).all())
            back = vp.body_action_to_command(norm, yaw, -35.0)
            np.testing.assert_allclose(back.velocity, cmd.velocity, atol=1e-4)
            self.assertAlmostEqual(drone.wrap(back.yaw - cmd.yaw), 0.0, places=3)
            self.assertAlmostEqual(back.pitch, cmd.pitch, places=3)

    def test_stac_zero_for_consistent_chunks_and_positive_for_erratic(self):
        c1 = np.array([[0.1, 0, 0, 0, 0], [0.2, 0, 0, 0, 0], [0.3, 0, 0, 0, 0], [0.4, 0, 0, 0, 0]])
        c2 = np.array([[0.2, 0, 0, 0, 0], [0.3, 0, 0, 0, 0], [0.4, 0, 0, 0, 0], [0.5, 0, 0, 0, 0]])
        self.assertAlmostEqual(vp.stac_score(c1, c2), 0.0, places=6)
        c_bad = c2 + 0.5
        self.assertGreater(vp.stac_score(c1, c_bad), 0.4)


class TestVLAEval(unittest.TestCase):
    def test_behavioral_owner_identifies_followed_car(self):
        drone_pos = np.array([0.0, 0.0, 15.0])
        cars = np.array([[20.0, 0.0, 0.0], [32.0, 0.0, 0.0], [20.0, 0.0, 7.5]])  # car 2 is on overpass
        own, dist = vla_eval.behavioral_owner(drone_pos, 0.0, -37.0, cars, target_z=0.0)
        self.assertEqual(own, 0)
        self.assertLess(dist, 1.0)
        # Switch drone to follow car 1
        own2, _ = vla_eval.behavioral_owner(np.array([12.0, 0.0, 15.0]), 0.0, -37.0, cars, target_z=0.0)
        self.assertEqual(own2, 1)

