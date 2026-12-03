"""Search after a confirmed loss (the demo program's response, docs/demo_app.md 7): fly to where the target should be
and lock on again when a car of the sentence's colour shows up there.

When the monitor's alarm is confirmed as a loss (monitor_v2.confirm), the drone stops holding and follows a predicted
point instead: the target's last estimate moved on at its last estimated velocity (a car hidden under an overpass
keeps driving). Each tick, every detection with a world position within `radius_m + grow_mps * elapsed` of that point
whose colour is compatible with the sentence (monitor_v2.mismatch_compat < `colour_max`) is a candidate; the nearest
one becomes the followed track (tracker.adopt). After `search_s` without one, the search fails and the drone holds.

Uses only what the drone has: its detections and their positions, the frame, the sentence's colour family and the
filter of the lost track. Whether the car found is the target is scored afterwards from the simulator, never here.
"""
import numpy as np

from . import colour_check as cc, monitor_v2

SEARCH_S = 12.0
RADIUS_M = 6.0
GROW_MPS = 1.0
COLOUR_MAX = 0.5


class Reacquire:
    def __init__(self, family, colour_rule, dt, search_s=SEARCH_S, radius_m=RADIUS_M, grow_mps=GROW_MPS,
                 colour_max=COLOUR_MAX):
        self.family, self.rule, self.dt = family, colour_rule, dt
        self.search_s, self.radius_m, self.grow_mps, self.colour_max = search_s, radius_m, grow_mps, colour_max
        self.state = "idle"          # idle, searching, found, failed
        self.k0 = self.p0 = self.v0 = self.yaw = None
        self.found_at = None
        self.events = []             # (tick, state)

    def start(self, k, filt):
        """Start searching from the lost track's filter."""
        p = np.asarray(filt.position, float)
        v = np.asarray(filt.velocity, float) if filt.velocity is not None else np.zeros(2)
        self.k0, self.p0, self.v0 = k, p.copy(), np.r_[v[:2], 0.0]
        self.yaw = filt.yaw
        self.state = "searching"
        self.events.append((k, "searching"))

    def predicted(self, k):
        return self.p0 + self.v0 * (k - self.k0) * self.dt

    def radius(self, k):
        return self.radius_m + self.grow_mps * (k - self.k0) * self.dt

    def step(self, k, rgb, dets):
        """The detection to lock on to at tick k, or None (and the state moves to 'failed' after search_s)."""
        if self.state != "searching":
            return None
        if (k - self.k0) * self.dt > self.search_s:
            self.state = "failed"
            self.events.append((k, "failed"))
            return None
        centre, r = self.predicted(k), self.radius(k)
        best, best_d = None, np.inf
        for d in dets:
            if d.position is None:
                continue
            dist = float(np.linalg.norm(np.asarray(d.position, float)[:2] - centre[:2]))
            if dist > r or dist >= best_d:
                continue
            g1c = monitor_v2.mismatch_compat(cc.box_features(rgb, d.box, self.rule), self.family, self.rule)
            if np.isfinite(g1c) and g1c < self.colour_max:
                best, best_d = d, dist
        if best is not None:
            self.state, self.found_at = "found", k
            self.events.append((k, "found"))
        return best
