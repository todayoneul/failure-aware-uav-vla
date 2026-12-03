"""The frozen monitor in flight, computing only what its chosen signals need (docs/failure_map.md 12).

monitor.MonitorStream computes every candidate signal each tick (the shadow flights of stage 4 kept them all to
compare with the record), including the layer 1 colour and DINOv2 features that the frozen rule does not use, and
took 6.25 ms per tick. LiveMonitor gives the same score, alarm and layer scores from the chosen signals alone:

    layers 2, 3   ChosenStream: signals_stream.Stream with the state it keeps updated every tick (cheap) and only the
                  chosen signals' values computed (the projection, crossing and depth-ray signals are skipped
                  unless chosen)
    layer 1       Layer1Stream only when a layer 1 signal is chosen, or g4 is needed to declare identity_unknown
                  (a crossing signal chosen); `needs_frame` tells the caller whether to pass colour and appearance
                  features at all
    pick check    unchanged (once, at the lock)

and declares the failure type at each alarm tick (monitor.declare). A version 2 rule (src/car_follow/monitor_v2.py)
uses the compatible-colour pick check and confirms each alarm's type monitor_v2.DEFER_S later (`confirmed`). monitor.py, signals.py and signals_stream.py are
not changed (their hashes are in outputs/failure_map/monitor_rule.json); scripts/live_check.py checks the equality on
every open flight record and in flight.
"""
import numpy as np

from . import estimate, monitor_v2
from .monitor import (ALL_SIGNALS, CROSS_SIGNALS, LAYER1, LAYERS, PICK, Layer1Stream, Rank, declare, pick_score)
from .signals import (ASSOC_WINDOW_S, CAMERA, DT, SHAPE_MIN_TICKS, SHAPE_WINDOW_S, SIGNALS, UNMATCHED_WINDOW_S,
                      closest_approach, depth_view_margin_deg, project)
from .signals_stream import Stream


class ChosenStream(Stream):
    """signals_stream.Stream.step restricted to the signals in `names` (the others stay NaN). The state updates are
    those of Stream.step, every tick, so each chosen value equals Stream's."""

    def __init__(self, ticks, names, dt=DT, camera=CAMERA):
        super().__init__(ticks, dt, camera)
        self.need = set(names) & set(SIGNALS)
        self.out = {name: np.full(ticks, np.nan) for name in self.need}

    def step(self, k, row):
        dt, lock, need = self.dt, self.lock, self.need
        z_est = np.asarray(row["est_pos"], float)
        if np.isfinite(z_est[2]):
            self.zlast = float(z_est[2])
        self.est[k] = z_est[:2]
        vals = {}
        if lock is None or k < lock:
            return vals
        ts = float(row["target_score"])
        matched = bool(np.isfinite(ts))
        alive = bool(row["track_id"] >= 0)
        self.matched[k] = matched
        if matched:
            self.last_match = k
        w2 = int(round(UNMATCHED_WINDOW_S / dt))
        if "unmatched_s" in need:
            vals["unmatched_s"] = (k - (self.last_match if self.last_match is not None else lock)) * dt
        if "unmatched_ratio" in need:
            vals["unmatched_ratio"] = float(np.mean(~self.matched[max(lock, k + 1 - w2):k + 1]))
        gate, innov = float(row["tgt_gate"]), float(row["tgt_innov"])
        ir = innov / gate if matched and np.isfinite(innov) and gate > 0 else np.nan
        if "innov_ratio" in need:
            vals["innov_ratio"] = ir
        if "est_jump_m" in need and k >= max(lock, 2):
            a, b, c = self.est[k - 2], self.est[k - 1], self.est[k]
            vals["est_jump_m"] = float(np.linalg.norm(c - (2 * b - a))) if np.isfinite([a, b, c]).all() else np.nan
        near1 = float(row["tgt_near1"])
        if "near_det_m" in need:
            vals["near_det_m"] = near1 if alive else np.nan
        if "pred_off_box" in need:
            pred = np.asarray(row["tgt_pred"], float)
            v = np.nan
            if alive and np.isfinite(pred).all() and np.isfinite(self.zlast):
                uv = project((pred[0], pred[1], self.zlast + estimate.AIM_ABOVE_M), row["log_position"],
                             row["log_yaw"], row["log_pitch"], self.camera)
                if uv is not None:
                    inside = any(b[0] <= uv[0] <= b[2] and b[1] <= uv[1] <= b[3] for b in row["det_box"])
                    v = 0.0 if inside else 1.0
            vals["pred_off_box"] = v
        box = np.asarray(row["box"], float)
        with np.errstate(invalid="ignore", divide="ignore"):
            wv, hv = box[2] - box[0], box[3] - box[1]
            self.area[k], self.aspect[k] = np.log(wv * hv), np.log(wv / hv)
        self.good[k] = matched and np.isfinite(self.area[k]) and np.isfinite(self.aspect[k])
        if "box_shape" in need:
            v = np.nan
            if self.good[k]:
                lo = max(lock, k - int(round(SHAPE_WINDOW_S / dt)))
                past = np.flatnonzero(self.good[lo:k]) + lo
                if len(past) >= SHAPE_MIN_TICKS:
                    v = max(abs(self.area[k] - np.median(self.area[past])),
                            abs(self.aspect[k] - np.median(self.aspect[past])))
            vals["box_shape"] = v
        if "tracks_in_gate" in need:
            vals["tracks_in_gate"] = float(row["tgt_tracks_in_gate"]) if alive and np.isfinite(gate) else np.nan
        if "near_ratio" in need:
            near2 = float(row["tgt_near2"])
            vals["near_ratio"] = near1 / near2 if alive and np.isfinite(near2) and near2 > 0 else np.nan
        if "cross_risk" in need:
            v = np.nan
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
                        v = -best
            vals["cross_risk"] = v
        if np.isfinite(box).all():
            if "depth_out_deg" in need:
                vals["depth_out_deg"] = -depth_view_margin_deg(box, row["log_yaw"], row["log_pitch"], self.camera)
            if "edge_close_px" in need:
                vals["edge_close_px"] = -min(box[0], box[1], self.camera["width"] - box[2],
                                             self.camera["height"] - box[3])
        self.score[k] = ts if matched else 0.0
        if "score_low" in need:
            lo = max(lock, k + 1 - w2)
            vals["score_low"] = 1.0 if not alive else 1.0 - float(np.mean(self.score[lo:k + 1]))
        self.cost[k] = (1.0 if not np.isfinite(ir) else ir) if matched else 1.0
        if "assoc_cost" in need:
            vals["assoc_cost"] = float(np.max(self.cost[max(lock, k + 1 - int(round(ASSOC_WINDOW_S / dt))):k + 1]))
        for name, v in vals.items():
            self.out[name][k] = v
        return vals


class LiveMonitor:
    """The frozen rule (outputs/failure_map/monitor_rule.json) tick by tick from its chosen signals only.

    set_lock(k, pick_raw)   at the lock tick, before step(k)
    step(k, row, ...)       every tick: row as shadow.row_at gives it; the layer 1 features only if needs_frame.
                            Returns (alarm, declared type or None)."""

    def __init__(self, rule, ticks, family, dt=DT):
        self.rule = rule
        self.chosen, self.k, self.tau = list(rule["chosen"]), int(rule["k"]), float(rule["dev_tau"])
        self.version = int(rule.get("version", 1))
        self.tick_chosen = [c for c in self.chosen if c in ALL_SIGNALS]
        self.pick_chosen = [c for c in self.chosen if c in PICK or c in monitor_v2.PICK_V2]
        self.ranks = {n: Rank(quantiles=rule["ranks"][n]) for n in self.tick_chosen + self.pick_chosen
                      if n in rule["ranks"]}
        self.s23 = ChosenStream(ticks, self.tick_chosen, dt)
        need_g4 = any(c in CROSS_SIGNALS for c in self.tick_chosen)
        self.needs_frame = any(c in LAYER1 for c in self.tick_chosen) or need_g4
        self.s1 = Layer1Stream(ticks, family, rule["colour_rule"], dt) if self.needs_frame else None
        self.u = {n: np.zeros(ticks) for n in self.tick_chosen}
        self.score = np.zeros(ticks)
        self.alarm = np.zeros(ticks, bool)
        self.layer = {name: np.zeros(ticks) for name in LAYERS + ("geometry",)}
        self.box_present = np.zeros(ticks, bool)
        self.types = np.full(ticks, "", object)
        self.pending = []           # version 2: (alarm tick, declared type) waiting for confirmation
        self.confirmed = []         # version 2: (alarm tick, declared type, confirmed type)
        self.defer = int(round(monitor_v2.DEFER_S / dt))
        self.run = 0
        self.pick_u = None
        self.lock = None

    def set_lock(self, k, pick_raw=None):
        self.lock = k
        self.s23.set_lock(k)
        if self.s1 is not None:
            self.s1.set_lock(k)
        if pick_raw is not None:
            self.pick_u = pick_score(pick_raw, self.ranks, self.pick_chosen, self.rule.get("pick_map"))

    def step(self, k, row, tgt_colour=None, tgt_hist=None, tgt_app=None, det_colours=None):
        sig = self.s23.step(k, row)
        if self.s1 is not None:
            sig = {**sig, **self.s1.step(k, tgt_colour, tgt_hist, tgt_app, det_colours)}
        self.box_present[k] = bool(np.isfinite(np.asarray(row["box"], float)).all())
        total = 0.0
        for name in self.tick_chosen:
            if name in sig:
                u = float(self.ranks[name](np.array([sig[name]]))[0])
                self.u[name][k] = u
                layer = ALL_SIGNALS[name][0]
                self.layer[layer][k] = max(self.layer[layer][k], u)
                total = max(total, u)
        self.score[k] = total
        self.run = self.run + 1 if total >= self.tau else 0
        self.alarm[k] = self.run >= self.k or (k == self.lock and self.pick_u is not None and self.pick_u >= self.tau)
        kind = None
        if self.alarm[k]:
            g4 = self.s1.out["g4_matches"] if self.s1 is not None else None
            kind = declare(k, self.layer, self.u, self.tau, self.lock, self.pick_u, self.box_present, g4)
            self.types[k] = kind
            if self.version >= 2:
                self.pending.append((k, kind))
        if self.pending and self.pending[0][0] + self.defer <= k:
            self.confirm_due(k)
        return bool(self.alarm[k]), kind

    def confirm_due(self, k, final=False):
        """Confirm the pending alarms whose window has passed (all of them at the end of the flight with `final`)."""
        while self.pending and (final or self.pending[0][0] + self.defer <= k):
            a, kind = self.pending.pop(0)
            self.confirmed.append((a, kind, monitor_v2.confirm(kind, a, self.box_present[:k + 1],
                                                               self.layer["geometry"][:k + 1], self.tau)))

    def confirmed_at(self, alarm_tick):
        return next((c for a, _, c in self.confirmed if a == alarm_tick), None)
