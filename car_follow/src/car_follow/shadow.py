"""The frozen monitor running in flight, record only (docs/monitor_plan.md 4.6, the shadow flights): it reads what
the flight already has at each tick and never changes detection, tracking or following.

scripts/demo1_eval.py --shadow creates one Shadow per flight and calls
    pick(k, rgb, record)   at the pick's tick: layer 1's pick check (G1 of the picked box, G2) on that frame
    lock(k)                when the target's track is locked
    step(k, row, rgb)      every tick after perception and logging: the tick's monitor fields (as
                           signals_stream.stream_rows gives them from a finished record), and the RGB frame
and saves arrays() next to the flight record. scripts/monitor_offline.py shadow then computes everything again from
the saved record and compares tick by tick, and reports the monitor's time per tick.
"""
import json
import time

import numpy as np

from . import colour_check as cc, monitor_v2
from .appearance import APPEARANCE_EVERY, HIST_SIZE, colour_row
from .live_monitor import LiveMonitor
from .monitor import PICK, MonitorStream, pick_signals


class Shadow:
    def __init__(self, rule, ticks, family, appearance, chosen_only=False, act=False):
        """`chosen_only`: compute only what the rule's chosen signals need (live_monitor.LiveMonitor); the colour
        rows and appearance features are then computed only if the rule needs them (LiveMonitor.needs_frame).
        `act` (the demo program only): the first alarm holds the drone (`held`, demo1_eval.fly_trial hovers) and
        keeps the declared type (`kind`) until `resume`."""
        self.rule = rule
        self.colour_rule = rule["colour_rule"]
        self.family = family
        self.app = appearance
        self.chosen_only = chosen_only
        self.mon = LiveMonitor(rule, ticks, family) if chosen_only else MonitorStream(rule, ticks, family)
        self.frame = not chosen_only or self.mon.needs_frame
        self.act, self.held, self.held_at, self.kind, self.quiet_until = act, False, None, None, -1
        self.events = []        # (tick, type) of every alarm that held the drone
        n = ticks
        self.tgt_colour = np.full((n, 3), np.nan)
        self.tgt_hist = np.full((n, HIST_SIZE), np.nan, np.float32)
        self.tgt_app = None
        self.det_colour = []
        self.seconds = np.zeros(n)
        self.pick_raw = None
        self.pick_ms = None

    def pick(self, k, rgb, record):
        t0 = time.perf_counter()
        feats = [cc.box_features(rgb, b, self.colour_rule) for b in record["boxes"]]
        fams = [cc.family(f, self.colour_rule) for f in feats]
        g1 = cc.mismatch(feats[record["top"]], self.family, self.colour_rule)
        g2 = sum(f == self.family for f in fams)
        self.pick_raw = pick_signals(record, g1, g2)
        if int(self.rule.get("version", 1)) >= 2:   # v1's pick signals are kept too, for the v1-v2 comparison
            ok = monitor_v2.compatible(self.family)
            g1c = monitor_v2.mismatch_compat(feats[record["top"]], self.family, self.colour_rule)
            self.pick_raw.update(monitor_v2.pick_signals(record, g1c, sum(f in ok for f in fams)))
        self.pick_ms = 1000 * (time.perf_counter() - t0)

    def lock(self, k):
        self.mon.set_lock(k, self.pick_raw)

    def step(self, k, row, rgb):
        t0 = time.perf_counter()
        if not self.frame:
            self.respond(k, self.mon.step(k, row))
            self.seconds[k] = time.perf_counter() - t0
            return
        box = np.asarray(row["box"], float)
        tbox = box if np.isfinite(box).all() else None
        if tbox is not None:
            self.tgt_colour[k], self.tgt_hist[k] = colour_row(rgb, tbox, self.colour_rule)
        dcol = np.array([colour_row(rgb, b, self.colour_rule)[0] for b in row["det_box"]]).reshape(-1, 3)
        self.det_colour.append(dcol)
        app_row = np.full(0, np.nan)
        if k % APPEARANCE_EVERY == 0 and tbox is not None and self.app is not None:
            feats = self.app(rgb, [tbox])
            if self.tgt_app is None:
                self.tgt_app = np.full((len(self.seconds), feats.shape[1]), np.nan, np.float16)
            self.tgt_app[k] = feats[0]
        if self.tgt_app is not None:
            app_row = self.tgt_app[k]
        self.respond(k, self.mon.step(k, row, self.tgt_colour[k], self.tgt_hist[k], app_row, dcol))
        self.seconds[k] = time.perf_counter() - t0

    def respond(self, k, result):
        alarm, kind = result if isinstance(result, tuple) else (bool(result), None)
        if self.act and alarm and not self.held and k > self.quiet_until:
            self.held, self.held_at, self.kind = True, k, kind
            self.events.append((k, kind))

    def resume(self, k, quiet_s=2.0, dt=0.05):
        """Follow again (the demo's button); alarms in the next `quiet_s` do not hold the drone again."""
        self.held, self.quiet_until = False, k + int(round(quiet_s / dt))

    def arrays(self):
        m = self.mon
        if self.chosen_only:
            m.confirm_due(len(self.seconds) - 1, final=True)
            out = {"sh_score": m.score, "sh_alarm": m.alarm, "sh_seconds": self.seconds,
                   "sh_types": m.types.astype(str),
                   "sh_confirmed": json.dumps([(int(a), d, c) for a, d, c in getattr(m, "confirmed", [])]),
                   "sh_pick": json.dumps({"raw": self.pick_raw, "u": m.pick_u, "ms": self.pick_ms}, default=float)}
            for name, v in m.s23.out.items():
                out[f"sh_sig_{name}"] = v
            for name, v in m.layer.items():
                out[f"sh_layer_{name}"] = v
            return out
        out = {"sh_score": m.score, "sh_alarm": m.alarm, "sh_seconds": self.seconds,
               "sh_tgt_colour": self.tgt_colour, "sh_tgt_hist": self.tgt_hist,
               "sh_tgt_app": self.tgt_app if self.tgt_app is not None else np.zeros((len(self.seconds), 0), np.float16),
               "sh_det_colour": np.concatenate(self.det_colour) if self.det_colour else np.zeros((0, 3)),
               "sh_pick": json.dumps({"raw": self.pick_raw, "u": m.pick_u, "ms": self.pick_ms}, default=float)}
        for name, v in {**m.s23.out, **m.s1.out}.items():
            out[f"sh_sig_{name}"] = v
        for name, v in m.layer.items():
            out[f"sh_layer_{name}"] = v
        return out


def row_at(k, ev, flog, log):
    """Tick k's monitor fields in flight, with the dtypes the saved record will have (flight_log.arrays)."""
    row = {"box": ev["box"][k], "track_id": ev["track_id"][k], "est_pos": ev["est_pos"][k],
           "target_score": ev["target_score"][k], "log_position": log["position"][k], "log_yaw": log["yaw"][k],
           "log_pitch": log["pitch"][k]}
    for key, v in flog.tgt.items():
        row[key] = v[k]
    det_tick = flog.det["det_tick"]
    i0 = next((i for i in range(len(det_tick) - 1, -1, -1) if det_tick[i] != k), -1) + 1
    row["det_box"] = np.asarray(flog.det["det_box"][i0:], np.float32).reshape(-1, 4)
    trk_tick = flog.trk["trk_tick"]
    j0 = next((i for i in range(len(trk_tick) - 1, -1, -1) if trk_tick[i] != k), -1) + 1
    row["trk_id"] = np.asarray(flog.trk["trk_id"][j0:], np.int32)
    row["trk_pos"] = np.asarray(flog.trk["trk_pos"][j0:], np.float32).reshape(-1, 3)
    row["trk_vel"] = np.asarray(flog.trk["trk_vel"][j0:], np.float32).reshape(-1, 2)
    return row


def chosen_pick(rule):
    return [c for c in rule["chosen"] if c in PICK]
