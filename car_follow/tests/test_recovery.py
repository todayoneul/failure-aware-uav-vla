"""Unit tests for ReacquireV2, SwitchRecover and RecoveryCoordinator (no simulator, no GPU)."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.car_follow import appearance, reacquire_v2 as r2, recovery, switch_recover as sr, signals, tracker


def _make_colour_rule():
    p = Path(__file__).resolve().parents[1] / "outputs" / "failure_map" / "monitor_rule_v2.json"
    return json.loads(p.read_text(encoding="utf-8"))["colour_rule"]


def _solid_rgb(color_rgb, h=540, w=960):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = color_rgb
    return img


class TestReacquireV2(unittest.TestCase):
    def test_corridor_fallback_and_projection(self):
        pts, s = r2.build_road_corridor(None, np.array([0.0, 0.0, 0.0]), np.array([8.0, 0.0, 0.0]))
        self.assertGreater(s[-1], 100.0)
        s_val, lat = r2.project_onto_corridor([40.0, 3.0], pts, s)
        self.assertAlmostEqual(s_val, 40.0, delta=1.0)
        self.assertAlmostEqual(lat, 3.0, delta=0.5)

    def test_rejects_overpass_upper_deck_and_locks_road_level_car(self):
        rule = _make_colour_rule()
        rgb = _solid_rgb((30, 80, 230))  # pure blue
        rec = r2.ReacquireV2("blue", rule, dt=0.05, wmap=None, confirm_ticks=3)
        _, proto = appearance.colour_row(rgb, (100, 100, 180, 180), rule)
        rec.start(100, np.array([0.0, 0.0, 0.0]), np.array([8.0, 0.0, 0.0]), z_road=0.0,
                  proto_hist=proto, k_last_match=60)
        upper = tracker.Detection((100.0, 100.0, 180.0, 180.0), 0.9, np.array([30.0, 0.0, 7.0]))
        road = tracker.Detection((300.0, 200.0, 380.0, 280.0), 0.9, np.array([35.0, 1.0, 0.1]))
        self.assertIsNone(rec.step(101, rgb, rgb[:, :, ::-1], [upper]))
        self.assertIsNone(rec.step(102, rgb, rgb[:, :, ::-1], [upper, road]))
        self.assertIsNone(rec.step(103, rgb, rgb[:, :, ::-1], [upper, road]))
        found = rec.step(104, rgb, rgb[:, :, ::-1], [upper, road])
        self.assertIs(found, road)
        self.assertEqual(rec.state, "found")


class TestSwitchRecover(unittest.TestCase):
    def test_ray_anchored_reset_recovers_estimate_drift(self):
        rule = _make_colour_rule()
        rgb = _solid_rgb((30, 80, 230))
        drone_pos = np.array([0.0, 0.0, 15.0])
        yaw, pitch = 0.0, -35.0
        car_pos = np.array([20.0, 0.0, 0.0])
        u, v = signals.project(car_pos, drone_pos, yaw, pitch)
        box = (u - 30.0, v - 60.0, u + 30.0, v)
        _, proto = appearance.colour_row(rgb, box, rule)
        drifted_det = tracker.Detection(box, 0.9, np.array([25.0, 0.0, 0.0]))
        last_row = {"k": 200, "box": np.array(box), "est_pos": np.array([24.5, 0.0, 0.0]),
                    "log_position": drone_pos, "log_yaw": yaw, "log_pitch": pitch}
        hist = [{"k": 190, "box": np.array(box), "est_pos": car_pos, "vel": np.zeros(3),
                 "drone_pos": drone_pos, "drone_yaw": yaw, "drone_pitch": pitch}]
        rec = sr.SwitchRecover("blue", rule, dt=0.05)
        fresh, st = rec.start(201, rgb, rgb[:, :, ::-1], [drifted_det], last_row, hist,
                              z_road=0.0, proto_hist=proto, extra_alarmed=True)
        self.assertEqual(st, "relocked")
        self.assertIsNotNone(fresh)
        self.assertIsNot(fresh.box, drifted_det.box)
        self.assertLess(abs(fresh.position[0] - (car_pos[0] + sr.RAY_PUSH_M)), 0.25)

    def test_twin_ambiguity_without_vlm_declares_identity_unknown(self):
        rule = _make_colour_rule()
        rgb = _solid_rgb((30, 80, 230))
        _, proto = appearance.colour_row(rgb, (100, 100, 160, 160), rule)
        rec = sr.SwitchRecover("blue", rule, dt=0.05, widen_s=0.1)
        last_row = {"k": 200, "box": np.array([np.nan] * 4), "est_pos": np.array([20.0, 0.0, 0.0]),
                    "log_position": np.array([0.0, 0.0, 15.0]), "log_yaw": 0.0, "log_pitch": -35.0}
        _, st = rec.start(201, rgb, rgb[:, :, ::-1], [], last_row, [], z_road=0.0, proto_hist=proto,
                          extra_alarmed=False)
        self.assertEqual(st, "widening")
        d1 = tracker.Detection((100.0, 100.0, 160.0, 160.0), 0.9, np.array([19.5, 0.0, 0.0]))
        d2 = tracker.Detection((200.0, 100.0, 260.0, 160.0), 0.9, np.array([20.6, 0.0, 0.0]))
        found, st2 = rec.step(205, rgb, rgb[:, :, ::-1], [d1, d2], last_row)
        self.assertIsNone(found)
        self.assertEqual(st2, "identity_unknown")


class TestRecoveryCoordinator(unittest.TestCase):
    def test_coordinator_dispatches_loss_to_reacquire_v2(self):
        rule = _make_colour_rule()
        rgb = _solid_rgb((30, 80, 230))
        bgr = rgb[:, :, ::-1]
        _, proto = appearance.colour_row(rgb, (100, 100, 180, 180), rule)

        class _DummyMon:
            lock = 10

        class _DummyExtra:
            alarm = np.zeros(500, dtype=bool)

        class _DummyShadow:
            mon = _DummyMon()
            extra = _DummyExtra()
            held = True
            held_at = 100
            kind = "loss"
            quiet_until = -1
            last_row = None
            last_extra_alarm_tick = -1
            relocked = []

            def alarm_at(self, k):
                return False

            def confirmed_at(self, k):
                return "loss"

            def relock(self, k):
                self.relocked.append(k)

        sh = _DummyShadow()
        coord = recovery.RecoveryCoordinator(sh, "blue", rule, dt=0.05, wmap=None,
                                             enable_redesignate=False, enable_reacquire=True,
                                             enable_switch_recover=True)
        coord.last_healthy_k = 60
        coord.last_healthy_pos = np.array([0.0, 0.0, 0.0])
        coord.last_healthy_vel = np.array([8.0, 0.0, 0.0])
        coord._proto_hists = [proto]
        found, override = coord(105, bgr, [], None)
        self.assertIsNone(found)
        self.assertIsNotNone(override)
        self.assertFalse(sh.held)
        self.assertEqual(coord.reacquire.state, "searching")

