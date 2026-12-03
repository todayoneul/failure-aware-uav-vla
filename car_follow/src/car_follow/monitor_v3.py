"""Monitor v3 (docs/failure_map.md 14): monitor v2 plus one rule for the estimate switch, decided on open dev flights.

The blind spot of v2 (README 4.5): in a tight queue the box stays on the target but the tracked position slides
towards the car right ahead or behind, until the estimate sits between the two cars and the car nearest to it is the
other one. Two facts the drone can compute in flight show this state:

1. Ray residual. The ray through the bottom centre of the target's box, cut at the estimate's own height, lands at a
   distance from the estimate that depends on the view (the bottom edge is not the car's centre) but changes slowly.
   When the estimate leaves the car in the box, it jumps. The signal is the residual minus its median over the last
   BASE_S seconds of matched ticks (at least BASE_MIN of them).
2. Neighbour separation. The horizontal distance from the target's track to the nearest other track that has been
   matched at least NEIGHBOUR_HITS times. Two cars in one lane cannot be closer than about a car length, so a
   distance under SEP_M means one of the two positions is wrong.

The extra alarm is raised on a tick where the residual jump is over JUMP_M and the separation under SEP_M (PERSIST
ticks in a row). v3 alarms when v2 does or the extra rule does. An extra alarm is declared 'silent' and confirmed DEFER_S
later as in v2 (monitor_v2.confirm). Causal and ground-truth blind: it reads est_pos, box, target_score, the drone's
pose and the tracks (signals.MONITOR_KEYS). Pure numpy.
"""
import math

import numpy as np

from . import signals

VERSION = 3
DT = 0.05
BASE_S = 10.0
BASE_MIN = 20
JUMP_M = 1.25
SEP_M = 2.5
NEIGHBOUR_HITS = 20
PERSIST = 1
PARAMS = {"base_s": BASE_S, "base_min": BASE_MIN, "jump_m": JUMP_M, "sep_m": SEP_M,
          "neighbour_hits": NEIGHBOUR_HITS, "persist": PERSIST}


def ray_residual(box, est, position, yaw, pitch):
    """Horizontal distance (m) from the estimate to the ray through the box's bottom centre cut at the estimate's
    height; NaN when the ray does not go down."""
    d = signals._ray(((box[0] + box[2]) / 2.0, box[3]), yaw, pitch)
    if d[2] >= -1e-3:
        return math.nan
    t = (est[2] - position[2]) / d[2]
    p = np.asarray(position, float) + t * d
    return float(math.hypot(p[0] - est[0], p[1] - est[1]))


def neighbour_sep(track_id, trk_id, trk_pos, trk_hits, min_hits=NEIGHBOUR_HITS):
    """Horizontal distance (m) from the target's track to the nearest other track with at least min_hits; NaN if
    either is missing."""
    trk_id = np.asarray(trk_id)
    me = np.flatnonzero(trk_id == track_id)
    if track_id < 0 or not len(me):
        return math.nan
    p0 = np.asarray(trk_pos[me[0]][:2], float)
    best = math.inf
    for i in range(len(trk_id)):
        if i == me[0] or trk_hits[i] < min_hits:
            continue
        q = np.asarray(trk_pos[i][:2], float)
        if np.isfinite(q).all():
            best = min(best, float(math.hypot(q[0] - p0[0], q[1] - p0[1])))
    return best if math.isfinite(best) else math.nan


class Extra:
    """The extra rule tick by tick. step(k, row) with row holding box, est_pos, target_score, log_position, log_yaw,
    log_pitch, track_id, trk_id, trk_pos, trk_hits (this tick's tracks). Returns True on an extra alarm tick."""

    def __init__(self, ticks, params=None, dt=DT):
        p = dict(PARAMS, **(params or {}))
        self.jump, self.sep_m, self.hits = p["jump_m"], p["sep_m"], int(p["neighbour_hits"])
        self.persist, self.base_min = int(p["persist"]), int(p["base_min"])
        self.window = int(round(p["base_s"] / dt))
        self.resid = np.full(ticks, np.nan)
        self.jumpv = np.full(ticks, np.nan)
        self.sep = np.full(ticks, np.nan)
        self.alarm = np.zeros(ticks, bool)
        self.good = []          # ticks with a residual, in order
        self.lock = None
        self.run = 0

    def set_lock(self, k):
        self.lock = k

    def step(self, k, row):
        if self.lock is None or k < self.lock:
            return False
        box, est = np.asarray(row["box"], float), np.asarray(row["est_pos"], float)
        if np.isfinite(row["target_score"]) and np.isfinite(box).all() and np.isfinite(est).all():
            r = ray_residual(box, est, row["log_position"], float(row["log_yaw"]), float(row["log_pitch"]))
            if math.isfinite(r):
                past = [self.resid[i] for i in self.good if i >= k - self.window]
                if len(past) >= self.base_min:
                    self.jumpv[k] = r - float(np.median(past))
                self.resid[k] = r
                self.good.append(k)
                while self.good and self.good[0] < k - self.window:
                    self.good.pop(0)
        self.sep[k] = neighbour_sep(int(row["track_id"]), row["trk_id"], row["trk_pos"], row["trk_hits"], self.hits)
        hit = bool(np.isfinite(self.jumpv[k]) and self.jumpv[k] > self.jump
                   and np.isfinite(self.sep[k]) and self.sep[k] < self.sep_m)
        self.run = self.run + 1 if hit else 0
        self.alarm[k] = self.run >= self.persist
        return bool(self.alarm[k])


def rows_of(record):
    """Per-tick rows of a flight record (the fields Extra reads), for offline use and the causality tests."""
    z = signals.monitor_view(record)
    n = len(z["track_id"])
    tr = np.searchsorted(np.asarray(z["trk_tick"]), np.arange(n + 1))
    for k in range(n):
        s = slice(tr[k], tr[k + 1])
        yield k, {"box": z["box"][k], "est_pos": z["est_pos"][k], "target_score": z["target_score"][k],
                  "log_position": z["log_position"][k], "log_yaw": z["log_yaw"][k], "log_pitch": z["log_pitch"][k],
                  "track_id": z["track_id"][k], "trk_id": z["trk_id"][s], "trk_pos": z["trk_pos"][s],
                  "trk_hits": z["trk_hits"][s]}


def extra_alarm(record, lock_tick, params=None, dt=DT):
    """The extra rule's alarm per tick on a flight record (all False without a lock)."""
    n = len(record["track_id"])
    ex = Extra(n, params, dt)
    if lock_tick is None:
        return ex.alarm, ex
    ex.set_lock(lock_tick)
    for k, row in rows_of(record):
        ex.step(k, row)
    return ex.alarm, ex


def flight_row_hits(flog, k):
    """trk_hits of tick k from the live flight log (shadow.row_at does not carry it)."""
    trk_tick = flog.trk["trk_tick"]
    j0 = next((i for i in range(len(trk_tick) - 1, -1, -1) if trk_tick[i] != k), -1) + 1
    return np.asarray(flog.trk["trk_hits"][j0:], np.int32)
