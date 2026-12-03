"""Monitor v3 in flight for the demo program: shadow.Shadow (v2, chosen signals only) plus monitor_v3.Extra.

The frozen files (shadow.py, live_monitor.py) are not edited. Shadow.step is called as before; then the extra rule
runs on the same row. An extra alarm on a tick where v2 is quiet is declared 'silent', holds the drone like any alarm
(Shadow.respond), and is confirmed DEFER_S later from the box's presence (monitor_v2.confirm), as scripts/monitor_v3.py
does on records. `install_row_hits()` makes shadow.row_at also carry the tracks' hit counts, which the extra rule needs.
"""
import numpy as np

from . import monitor_v2, monitor_v3, shadow

_ORIGINAL_ROW_AT = shadow.row_at


def _row_at_with_hits(k, ev, flog, log):
    row = _ORIGINAL_ROW_AT(k, ev, flog, log)
    row["trk_hits"] = monitor_v3.flight_row_hits(flog, k)
    return row


def install_row_hits():
    """demo1_eval calls shadow.row_at through the module, so this adds trk_hits to every row (idempotent)."""
    shadow.row_at = _row_at_with_hits


class ShadowV3(shadow.Shadow):
    def __init__(self, rule, ticks, family, params=None, act=True, dt=monitor_v3.DT):
        super().__init__(rule, ticks, family, None, chosen_only=True, act=act)
        self.extra = monitor_v3.Extra(ticks, params, dt)
        self.version = 3
        self.pending3, self.confirmed3 = [], []
        self.defer = int(round(monitor_v2.DEFER_S / dt))

    def lock(self, k):
        super().lock(k)
        self.extra.set_lock(k)

    def step(self, k, row, rgb):
        super().step(k, row, rgb)
        if "trk_hits" not in row:
            raise KeyError("row has no trk_hits: call shadow_v3.install_row_hits() before flying")
        hit = self.extra.step(k, row)
        if hit and not self.mon.alarm[k]:
            self.pending3.append(k)
            self.respond(k, (True, "silent"))
        while self.pending3 and self.pending3[0] + self.defer <= k:
            self._confirm(self.pending3.pop(0), k)

    def relock(self, k):
        """A new target track (re-designation, src/car_follow/redesignate.py): the extra rule's residual baseline
        belonged to the old track, so it starts again from this tick."""
        self.extra.good = []
        self.extra.run = 0
        self.extra.set_lock(k)

    def _confirm(self, a, k):
        self.confirmed3.append((a, "silent", monitor_v2.confirm("silent", a, self.mon.box_present[:k + 1], None,
                                                                self.mon.tau)))

    def finish(self):
        n = len(self.seconds) - 1
        while self.pending3:
            self._confirm(self.pending3.pop(0), n)

    def alarm_at(self, k):
        return bool(self.mon.alarm[k] or self.extra.alarm[k])

    def confirmed_at(self, alarm_tick):
        own = next((c for a, _, c in self.confirmed3 if a == alarm_tick), None)
        return own if own is not None else self.mon.confirmed_at(alarm_tick)

    def all_alarms(self):
        return self.mon.alarm | self.extra.alarm

    def all_confirmed(self):
        return sorted(list(getattr(self.mon, "confirmed", [])) + self.confirmed3)


def first_ticks(alarm):
    """The first tick of each alarm run."""
    a = np.asarray(alarm, bool)
    return [int(t) for t in np.flatnonzero(a) if t == 0 or not a[t - 1]]
