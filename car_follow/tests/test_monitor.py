"""The monitor (src/car_follow/monitor.py): rank scores, the alarm rule, and the tick-by-tick computation equal to the
whole-record one. Synthetic values only."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.car_follow import monitor as mon  # noqa: E402

RULE = {"centre_frac": 0.9, "light_pct": 50, "chroma_min": 5.5, "light_black": 55.0, "light_white": 56.0}
N, LOCK = 160, 10


def render(seed=0, switch_at=None):
    """Per-tick features of a blue target (and two detections a tick), the box colour turning black after
    `switch_at`; appearance at 5 Hz with a change after the switch; a few missing boxes."""
    rng = np.random.default_rng(seed)
    blue, black = (45.0, 30.0, 220.0), (30.0, 3.0, np.nan)
    tgt_colour = np.array([blue if switch_at is None or k < switch_at else black for k in range(N)])
    tgt_colour[[30, 31, 77]] = np.nan
    base = rng.normal(size=16)
    tgt_app = np.full((N, 16), np.nan, np.float16)
    for k in range(0, N, 4):
        v = base + 0.05 * rng.normal(size=16)
        if switch_at is not None and k >= switch_at:
            v = rng.normal(size=16)
        tgt_app[k] = v
    hist = rng.dirichlet(np.ones(8), size=N).astype(np.float32)
    hist[45] = np.nan
    det_tick = np.repeat(np.arange(N), 2)
    det_colour = np.array([blue if i % 2 == 0 else black for i in range(2 * N)])
    return {"tgt_colour": tgt_colour, "tgt_hist": hist, "tgt_app": tgt_app, "det_colour": det_colour}, det_tick


def same(a, b):
    return np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[~np.isnan(a)], b[~np.isnan(b)], atol=1e-12)


class TestRank(unittest.TestCase):
    def test_share_below(self):
        r = mon.Rank(np.arange(1000.0))
        self.assertEqual(float(r(np.array([-1.0]))[0]), 0.0)
        self.assertAlmostEqual(float(r(np.array([500.0]))[0]), 0.5, places=2)
        self.assertEqual(float(r(np.array([2000.0]))[0]), 1.0)
        self.assertEqual(float(r(np.array([np.nan]))[0]), 0.0)
        self.assertLess(float(r(np.array([999.0]))[0]), 1.0)   # the largest normal value is not above everything

    def test_round_trip_through_quantiles(self):
        r = mon.Rank(np.random.default_rng(1).normal(size=5000))
        r2 = mon.Rank(quantiles=r.q.tolist())
        x = np.linspace(-4, 4, 50)
        np.testing.assert_array_equal(r(x), r2(x))


class TestAlarm(unittest.TestCase):
    def test_k_ticks_in_a_row(self):
        s = np.array([0, 1, 1, 0, 1, 1, 1, 0], float)
        np.testing.assert_array_equal(mon.alarm(s, 0.5, 3), [0, 0, 0, 0, 0, 0, 1, 0])
        np.testing.assert_array_equal(mon.alarm(s, 0.5, 1), s > 0.5)

    def test_pick_check_fires_at_the_lock(self):
        a = mon.alarm(np.zeros(10), 0.5, 3, lock_tick=4, pick_u=0.9)
        self.assertTrue(a[4])
        self.assertEqual(a.sum(), 1)
        self.assertFalse(mon.alarm(np.zeros(10), 0.5, 3, lock_tick=4, pick_u=0.4).any())

    def test_pick_on_the_flight_scale(self):
        flight_max = np.linspace(0.99, 1.0, 101)                    # normal flights' maximum tick score
        self.assertAlmostEqual(mon.map_pick(0.9, flight_max), 0.999)
        self.assertEqual(mon.map_pick(1.0, flight_max), 1.0)
        self.assertEqual(mon.map_pick(0.3, None), 0.3)
        r = {"pick_g1": 0.9, "pick_g2_zero": 0.0}
        ranks = {"pick_g1": mon.Rank(np.linspace(0, 1, 11))}
        self.assertEqual(mon.pick_score(r, ranks, []), 0.0)
        self.assertGreater(mon.pick_score(r, ranks, ["pick_g1"], flight_max), 0.99)


class TestDeclare(unittest.TestCase):
    def test_types(self):
        n, tau = 6, 0.9
        hi, lo = np.ones(n), np.zeros(n)
        box = np.array([1, 1, 1, 0, 0, 1], bool)
        g4 = np.array([1, 1, 3, 1, 1, 1], float)
        d = lambda k, layers, u=None, pu=None: mon.declare(k, layers, u or {}, tau, 1, pu, box, g4)  # noqa: E731
        self.assertEqual(d(1, {}, pu=0.95), "first_pick")
        self.assertEqual(d(3, {"geometry": hi}), "loss_view")
        self.assertEqual(d(4, {"kinematic": hi}), "loss")
        self.assertEqual(d(2, {"kinematic": hi}, {"cross_risk": hi}), "identity_unknown")
        self.assertEqual(d(0, {"kinematic": hi}, {"cross_risk": hi}), "silent")      # only one box of the colour
        self.assertEqual(d(5, {"kinematic": hi}, {"unmatched_s": hi}), "loss")          # K1 with the box coasting
        self.assertEqual(d(5, {"kinematic": hi, "geometry": hi}, {"unmatched_s": hi}), "loss_view")
        self.assertEqual(d(5, {"grounding": hi, "self": hi}), "silent")
        self.assertEqual(d(5, {"self": hi, "grounding": lo}), "loss")
        self.assertEqual(set(mon.TYPE_GROUP.values()), {"first_pick", "loss", "silent"})


class TestLayer1(unittest.TestCase):
    def test_colour_switch_raises_g1_and_g3(self):
        r, det_tick = render(switch_at=100)
        s = mon.layer1_signals(r, det_tick, "blue", RULE, LOCK, N)
        self.assertTrue(np.isnan(s["g1_colour"][:LOCK]).all())
        self.assertLess(np.nanmax(s["g1_colour"][LOCK:95]), 0.1)
        self.assertGreater(s["g1_colour"][130], 0.9)
        self.assertTrue(np.isnan(s["g3_app"][:LOCK + 40]).all())   # the prototype is made first
        self.assertGreater(np.nanmean(s["g3_app"][110:]), np.nanmean(s["g3_app"][55:95]) + 0.3)
        self.assertEqual(s["g4_matches"][50], 1.0)

    def test_stream_equals_record(self):
        for switch in (None, 100):
            r, det_tick = render(seed=3, switch_at=switch)
            full = mon.layer1_signals(r, det_tick, "blue", RULE, LOCK, N)
            st = mon.Layer1Stream(N, "blue", RULE)
            for k in range(N):
                if k == LOCK:
                    st.set_lock(k)
                st.step(k, r["tgt_colour"][k], r["tgt_hist"][k], r["tgt_app"][k], r["det_colour"][det_tick == k])
            for name in mon.LAYER1:
                self.assertTrue(same(st.out[name], full[name]), name)

    def test_no_lock_no_values(self):
        r, det_tick = render()
        s = mon.layer1_signals(r, det_tick, "blue", RULE, None, N)
        self.assertTrue(all(np.isnan(v).all() for v in s.values()))


if __name__ == "__main__":
    unittest.main()
