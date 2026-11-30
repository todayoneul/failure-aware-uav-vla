"""The layer 2 and 3 signals of src/car_follow/signals.py computed tick by tick, for the monitor in flight (the
shadow flights of docs/monitor_plan.md 4.6). Kept apart from signals.py so that file, fixed by the H1 rule
(outputs/failure_map/map_rule.json), stays unchanged. The formulas are those of signals.flight_signals restricted to
the last tick; tests/test_signals.py and scripts/monitor_offline.py stream check that the values are equal.
"""
import numpy as np

from . import estimate
from .signals import (ASSOC_WINDOW_S, CAMERA, DT, SHAPE_MIN_TICKS, SHAPE_WINDOW_S, SIGNALS, UNMATCHED_WINDOW_S,
                      _flat_rows, closest_approach, depth_view_margin_deg, monitor_view, project)


class Stream:
    """The same signals computed tick by tick in flight: `step(k, row)` gets tick k's monitor fields (the per-tick
    MONITOR_KEYS values at k, and 'det_box', 'trk_id', 'trk_pos', 'trk_vel' as this tick's rows) and returns the
    signals at k. Only what the formulas of flight_signals need is kept: the values must equal flight_signals on the
    finished record (tests/test_signals.py, scripts/monitor_offline.py stream)."""

    def __init__(self, ticks, dt=DT, camera=CAMERA):
        self.n, self.dt, self.camera = ticks, dt, camera
        self.lock = None
        self.matched = np.zeros(ticks, bool)
        self.score = np.zeros(ticks)
        self.cost = np.ones(ticks)
        self.est = np.full((ticks, 2), np.nan)
        self.area = np.full(ticks, np.nan)
        self.aspect = np.full(ticks, np.nan)
        self.good = np.zeros(ticks, bool)
        self.last_match = None
        self.zlast = np.nan
        self.out = {name: np.full(ticks, np.nan) for name in SIGNALS}

    def set_lock(self, k):
        self.lock = k

    def step(self, k, row):
        dt, lock = self.dt, self.lock
        z_est = np.asarray(row["est_pos"], float)
        if np.isfinite(z_est[2]):
            self.zlast = float(z_est[2])
        self.est[k] = z_est[:2]
        vals = {name: np.nan for name in SIGNALS}
        if lock is None or k < lock:
            return vals
        ts = float(row["target_score"])
        matched = bool(np.isfinite(ts))
        alive = bool(row["track_id"] >= 0)
        self.matched[k] = matched
        if matched:
            self.last_match = k
        w2 = int(round(UNMATCHED_WINDOW_S / dt))
        vals["unmatched_s"] = (k - (self.last_match if self.last_match is not None else lock)) * dt
        vals["unmatched_ratio"] = float(np.mean(~self.matched[max(lock, k + 1 - w2):k + 1]))
        gate, innov = float(row["tgt_gate"]), float(row["tgt_innov"])
        ir = innov / gate if matched and np.isfinite(innov) and gate > 0 else np.nan
        vals["innov_ratio"] = ir
        if k >= max(lock, 2):
            a, b, c = self.est[k - 2], self.est[k - 1], self.est[k]
            if np.isfinite([a, b, c]).all():
                vals["est_jump_m"] = float(np.linalg.norm(c - (2 * b - a)))
        near1 = float(row["tgt_near1"])
        vals["near_det_m"] = near1 if alive else np.nan
        pred = np.asarray(row["tgt_pred"], float)
        if alive and np.isfinite(pred).all() and np.isfinite(self.zlast):
            uv = project((pred[0], pred[1], self.zlast + estimate.AIM_ABOVE_M), row["log_position"], row["log_yaw"],
                         row["log_pitch"], self.camera)
            if uv is not None:
                inside = any(b[0] <= uv[0] <= b[2] and b[1] <= uv[1] <= b[3] for b in row["det_box"])
                vals["pred_off_box"] = 0.0 if inside else 1.0
        box = np.asarray(row["box"], float)
        with np.errstate(invalid="ignore", divide="ignore"):
            wv, hv = box[2] - box[0], box[3] - box[1]
            self.area[k], self.aspect[k] = np.log(wv * hv), np.log(wv / hv)
        self.good[k] = matched and np.isfinite(self.area[k]) and np.isfinite(self.aspect[k])
        if self.good[k]:
            lo = max(lock, k - int(round(SHAPE_WINDOW_S / dt)))
            past = np.flatnonzero(self.good[lo:k]) + lo
            if len(past) >= SHAPE_MIN_TICKS:
                vals["box_shape"] = max(abs(self.area[k] - np.median(self.area[past])),
                                        abs(self.aspect[k] - np.median(self.aspect[past])))
        if alive and np.isfinite(gate):
            vals["tracks_in_gate"] = float(row["tgt_tracks_in_gate"])
        near2 = float(row["tgt_near2"])
        if alive and np.isfinite(near2) and near2 > 0:
            vals["near_ratio"] = near1 / near2
        if alive:
            tid = row["track_id"]
            ids, pos, vel = row["trk_id"], np.asarray(row["trk_pos"], float), np.asarray(row["trk_vel"], float)
            me = [i for i in range(len(ids)) if ids[i] == tid]
            if me and np.isfinite(pos[me[0], :2]).all() and np.isfinite(vel[me[0]]).all():
                p0, v0 = pos[me[0], :2], vel[me[0]]
                best = np.inf
                for i in range(len(ids)):
                    if ids[i] != tid and np.isfinite(pos[i, :2]).all() and np.isfinite(vel[i]).all():
                        best = min(best, closest_approach(pos[i, :2] - p0, vel[i] - v0)[0])
                if np.isfinite(best):
                    vals["cross_risk"] = -best
        if np.isfinite(box).all():
            vals["depth_out_deg"] = -depth_view_margin_deg(box, row["log_yaw"], row["log_pitch"], self.camera)
            vals["edge_close_px"] = -min(box[0], box[1], self.camera["width"] - box[2], self.camera["height"] - box[3])
        self.score[k] = ts if matched else 0.0
        lo = max(lock, k + 1 - w2)
        vals["score_low"] = 1.0 if not alive else 1.0 - float(np.mean(self.score[lo:k + 1]))
        self.cost[k] = (1.0 if not np.isfinite(ir) else ir) if matched else 1.0
        vals["assoc_cost"] = float(np.max(self.cost[max(lock, k + 1 - int(round(ASSOC_WINDOW_S / dt))):k + 1]))
        for name, v in vals.items():
            self.out[name][k] = v
        return vals


def stream_rows(record):
    """Tick k's row for Stream.step from a finished record (for the equality checks)."""
    z = monitor_view(record)
    n = len(z["track_id"])
    det_rows, trk_rows = _flat_rows(z, "det", n), _flat_rows(z, "trk", n)
    per_tick = [key for key, v in z.items() if not key.startswith(("det_", "trk_")) and len(v) == n]
    for k in range(n):
        row = {key: z[key][k] for key in per_tick}
        row["det_box"] = z["det_box"][det_rows[k]:det_rows[k + 1]]
        for key in ("trk_id", "trk_pos", "trk_vel"):
            row[key] = z[key][trk_rows[k]:trk_rows[k + 1]]
        yield k, row
