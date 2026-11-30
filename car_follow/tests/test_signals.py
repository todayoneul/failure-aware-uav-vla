"""Stage 4 monitor signals (src/car_follow/signals.py) on a synthetic flight: causal, blind to ground truth, and
the values each signal should take."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.car_follow import estimate, signals  # noqa: E402

DT = 0.05
N = 200
LOCK = 25


def flight(gap=(), dropped_at=None, jump_at=None, wide_at=None, boxes_away_at=None):
    """The target drives +x at 10 m/s; the drone sits 20 m behind and 15 m up, looking at it. A second car drives
    alongside, 4 m to the left. The target track (id 1) is matched every tick after the lock unless in `gap`."""
    t = np.arange(N) * DT
    tx = 10.0 * t
    pitch = -math.degrees(math.atan2(15.0, 20.0))
    rec = {k: [] for k in ("det_tick", "det_box", "det_score", "det_pos", "trk_tick", "trk_id", "trk_pos", "trk_vel",
                           "trk_since", "trk_matched", "trk_box", "trk_score", "trk_hits")}
    ev = {"box": np.full((N, 4), np.nan), "track_id": np.full(N, -1), "est_pos": np.full((N, 3), np.nan),
          "tracks": np.full(N, 2), "detections": np.full(N, 2), "target_score": np.full(N, np.nan),
          "tgt_pred": np.full((N, 2), np.nan, np.float32), "tgt_gate": np.full(N, np.nan, np.float32),
          "tgt_innov": np.full(N, np.nan, np.float32), "tgt_near1": np.full(N, np.nan, np.float32),
          "tgt_near2": np.full(N, np.nan, np.float32), "tgt_in_gate": np.zeros(N, np.int16),
          "tgt_tracks_in_gate": np.zeros(N, np.int16), "tgt_round": np.zeros(N, np.int8),
          "log_position": np.stack([tx - 20.0, np.zeros(N), np.full(N, 15.0)], axis=1),
          "log_velocity": np.tile([10.0, 0.0, 0.0], (N, 1)), "log_yaw": np.zeros(N), "log_pitch": np.full(N, pitch),
          "log_t": t,
          # ground truth the monitor must never read
          "owner": np.zeros(N, int), "share": np.ones(N), "target_px": np.full(N, 2000), "hidden_by": np.full(N, -1),
          "car_px": np.full((N, 2), 2000), "target_det_score": np.full(N, 0.9)}
    since = 0.0
    for k in range(N):
        here = ev["log_position"][k]

        def box_of(x, y, scale=1.0):
            u, v = signals.project((x, y, estimate.AIM_ABOVE_M), here, 0.0, pitch)
            return (u - 40.0 * scale, v - 25.0, u + 40.0 * scale, v + 25.0)

        target_box = box_of(tx[k], 0.0, 2.0 if k == wide_at else 1.0)
        other_box = box_of(tx[k], 4.0)
        if k == boxes_away_at:
            target_box = (0.0, 0.0, 30.0, 20.0)
            other_box = (900.0, 0.0, 950.0, 20.0)
        seen = k not in gap
        dets = [(target_box, 0.9, (tx[k], 0.0, 0.0))] if seen else []
        dets.append((other_box, 0.8, (tx[k], 4.0, 0.0)))
        for b, s, p in dets:
            rec["det_tick"].append(k)
            rec["det_box"].append(b)
            rec["det_score"].append(s)
            rec["det_pos"].append(p)
        locked = k >= LOCK and (dropped_at is None or k < dropped_at)
        est = (tx[k] + (3.0 if jump_at is not None and k >= jump_at else 0.0), 0.0, 0.0)
        if k >= LOCK:
            ev["est_pos"][k] = est if seen or k < LOCK + 1 else ev["est_pos"][k - 1]
        if locked:
            ev["track_id"][k] = 1
            ev["tgt_pred"][k] = (tx[k], 0.0)
            ev["tgt_gate"][k] = 3.0 + 4.0 * (since + DT)
            ev["tgt_near1"][k] = 0.1 if seen else 4.0
            ev["tgt_near2"][k] = 4.0 if seen else np.nan
            ev["tgt_in_gate"][k] = 1 if seen else 0
            if seen:
                ev["target_score"][k] = 0.9
                ev["tgt_innov"][k] = 0.1
                ev["tgt_round"][k] = 1
                ev["box"][k] = target_box
                since = 0.0
            else:
                since += DT
        for tid, y, ok in ((1, 0.0, locked), (2, 4.0, True)):
            if not ok:
                continue
            rec["trk_tick"].append(k)
            rec["trk_id"].append(tid)
            rec["trk_pos"].append((tx[k], y, 0.0))
            rec["trk_vel"].append((10.0, 0.0))
            rec["trk_since"].append(since if tid == 1 else 0.0)
            rec["trk_matched"].append(seen if tid == 1 else True)
            rec["trk_box"].append(target_box if tid == 1 and seen else other_box if tid == 2 else (np.nan,) * 4)
            rec["trk_score"].append(0.9 if tid == 1 else 0.8)
            rec["trk_hits"].append(k)
    shapes = {"det_box": 4, "det_pos": 3, "trk_pos": 3, "trk_vel": 2, "trk_box": 4}
    for key, v in rec.items():
        a = np.asarray(v, dtype=bool if key == "trk_matched" else int if key in ("det_tick", "trk_tick", "trk_id",
                                                                                  "trk_hits") else float)
        ev[key] = a.reshape(-1, shapes[key]) if key in shapes else a
    return ev


def same(a, b):
    return np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[~np.isnan(a)], b[~np.isnan(b)])


class SignalTests(unittest.TestCase):
    def test_steady_flight_is_quiet(self):
        s = signals.flight_signals(flight(), LOCK)
        k = slice(LOCK + 70, N)
        self.assertTrue(np.all(s["unmatched_s"][k] == 0.0))
        self.assertTrue(np.all(s["unmatched_ratio"][k] == 0.0))
        self.assertTrue(np.allclose(s["innov_ratio"][k], 0.1 / 3.2))
        self.assertTrue(np.allclose(s["est_jump_m"][k], 0.0, atol=1e-9))
        self.assertTrue(np.all(s["pred_off_box"][k] == 0.0))
        self.assertTrue(np.allclose(s["box_shape"][k], 0.0, atol=1e-6))
        self.assertTrue(np.allclose(s["near_ratio"][k], 0.1 / 4.0))
        self.assertTrue(np.allclose(s["cross_risk"][k], -4.0))
        self.assertTrue(np.all(s["depth_out_deg"][k] < 0))          # inside the depth camera's view
        self.assertTrue(np.allclose(s["score_low"][k], 0.1))
        self.assertTrue(np.allclose(s["assoc_cost"][k], 0.1 / 3.2))

    def test_nothing_before_the_lock(self):
        s = signals.flight_signals(flight(), LOCK)
        for name, v in s.items():
            self.assertTrue(np.all(np.isnan(v[:LOCK])), name)
        s = signals.flight_signals(flight(), None)
        self.assertTrue(all(np.all(np.isnan(v)) for v in s.values()))

    def test_unmatched_gap(self):
        s = signals.flight_signals(flight(gap=range(100, 120)), LOCK)
        self.assertAlmostEqual(s["unmatched_s"][119], 1.0)
        self.assertAlmostEqual(s["unmatched_s"][120], 0.0)
        self.assertAlmostEqual(s["unmatched_ratio"][119], 20 / 40)
        self.assertAlmostEqual(s["score_low"][119], 1.0 - 0.9 * 20 / 40)
        self.assertEqual(s["assoc_cost"][110], 1.0)
        self.assertTrue(np.isnan(s["innov_ratio"][110]))
        self.assertAlmostEqual(s["near_det_m"][110], 4.0)

    def test_dropped_track(self):
        s = signals.flight_signals(flight(dropped_at=150, gap=range(140, N)), LOCK)
        self.assertEqual(s["score_low"][160], 1.0)
        self.assertTrue(np.isnan(s["near_det_m"][160]))
        self.assertAlmostEqual(s["unmatched_s"][160], (160 - 139) * DT)

    def test_estimate_jump_and_wide_box(self):
        s = signals.flight_signals(flight(jump_at=80, wide_at=90), LOCK)
        self.assertAlmostEqual(s["est_jump_m"][80], 3.0, places=6)
        self.assertAlmostEqual(s["est_jump_m"][81], 3.0, places=6)    # the CV prediction overshoots once
        self.assertAlmostEqual(s["box_shape"][90], math.log(2.0), places=6)

    def test_prediction_off_every_box(self):
        s = signals.flight_signals(flight(boxes_away_at=130), LOCK)
        self.assertEqual(s["pred_off_box"][130], 1.0)
        self.assertEqual(s["pred_off_box"][129], 0.0)

    def test_causal(self):
        rec = flight(gap=range(100, 120), jump_at=80, wide_at=90, dropped_at=170)
        full = signals.flight_signals(rec, LOCK)
        for upto in (LOCK, 60, 95, 110, 119, 150, 175):
            part = signals.flight_signals(signals.cut(rec, upto), LOCK)
            for name in full:
                self.assertTrue(same(part[name], full[name][:upto + 1]), (name, upto))

    def test_ground_truth_is_never_read(self):
        rec = flight(gap=range(100, 120))
        full = signals.flight_signals(rec, LOCK)
        scrambled = dict(rec)
        for key in signals.GROUND_TRUTH_KEYS:
            scrambled[key] = np.random.default_rng(0).permutation(rec[key])
        self.assertTrue(all(same(full[k], v) for k, v in signals.flight_signals(scrambled, LOCK).items()))
        bare = {k: v for k, v in rec.items() if k not in signals.GROUND_TRUTH_KEYS}
        self.assertTrue(all(same(full[k], v) for k, v in signals.flight_signals(bare, LOCK).items()))
        self.assertFalse(set(signals.MONITOR_KEYS) & set(signals.GROUND_TRUTH_KEYS))

    def test_depth_view_margin(self):
        pitch, f, cy = -35.0, 480.0, 270.0
        centre = (440.0, cy - 50.0, 520.0, cy)                      # bottom centre on the optical axis: 35 deg down
        self.assertAlmostEqual(signals.depth_view_margin_deg(centre, 0.0, pitch), 36.87 - 15.0, places=1)
        v = cy + f * math.tan(math.radians(25.0))                    # 60 deg down, past the 56.87 deg limit
        deep = (440.0, v - 50.0, 520.0, v)
        self.assertAlmostEqual(signals.depth_view_margin_deg(deep, 0.0, pitch), 36.87 - 40.0, places=1)

    def test_closest_approach(self):
        d, t = signals.closest_approach(np.array([10.0, 2.0]), np.array([-5.0, 0.0]))
        self.assertAlmostEqual(d, 2.0)
        self.assertAlmostEqual(t, 2.0)
        d, t = signals.closest_approach(np.array([30.0, 2.0]), np.array([-5.0, 0.0]))
        self.assertAlmostEqual(t, signals.CROSS_HORIZON_S)
        self.assertAlmostEqual(d, math.hypot(15.0, 2.0))

    def test_pick_signal(self):
        self.assertEqual(signals.pick_signals({"candidates": 3, "log_ratio": 9.5})["vlm_low_conf"], -9.5)
        self.assertEqual(signals.pick_signals({"candidates": 1, "log_ratio": None})["vlm_low_conf"], -np.inf)
        self.assertTrue(np.isnan(signals.pick_signals(None)["vlm_low_conf"]))


class StreamTests(unittest.TestCase):
    """The tick-by-tick computation (src/car_follow/signals_stream.py) equals the whole-record one."""

    def check(self, ev, lock):
        from src.car_follow import signals_stream
        full = signals.flight_signals(ev, lock)
        st = signals_stream.Stream(N)
        for k, row in signals_stream.stream_rows(ev):
            if lock is not None and k == lock:
                st.set_lock(k)
            st.step(k, row)
        for name in signals.SIGNALS:
            self.assertTrue(same(st.out[name], full[name]), name)

    def test_equal_on_every_flight_kind(self):
        for kw in ({}, {"gap": range(60, 80)}, {"dropped_at": 120}, {"jump_at": 90, "wide_at": 100},
                   {"boxes_away_at": range(70, 75)}):
            self.check(flight(**kw), LOCK)

    def test_nothing_before_the_lock(self):
        self.check(flight(), None)

if __name__ == "__main__":
    unittest.main()
