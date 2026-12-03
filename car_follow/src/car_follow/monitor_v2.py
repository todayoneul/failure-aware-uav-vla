"""Monitor v2 (docs/failure_map.md 13): two changes to the frozen stage 4 monitor, decided on the open fit flights.

1. Pick check with compatible colour families (G1c). The rendered grey cars look silver (white) or dark (black) at
   15 m, even under the ground-truth mask (grey 0/27 on the check scenes, docs/failure_map.md 4.3), and some white cars
   look grey. A 'gray' sentence therefore accepts a gray, white or black box, a 'white' sentence a white or gray box:
       G1c = 1 - sum of p(family) over the sentence's compatible families
   The distinctions the colour-blind wrong picks hinge on (black, blue, red, orange) are unchanged.
2. Failure type confirmed DEFER_S after the alarm. The alarm (and the stop) is not delayed; the type declared at the
   alarm tick (monitor.declare) is confirmed on the next DEFER_S: if the tracking box was present in less than
   LOSS_SHARE of those ticks, the target was lost (loss, or loss_view when the geometry layer was over tau in the
   window); otherwise the box stayed on a car, so a loss declared at the alarm becomes silent (possible switch).
   The first-pick type is kept.

Pure numpy; used by live_monitor.LiveMonitor (in flight) and scripts/monitor_v2.py (on flight records).
"""
import numpy as np

from .colour_check import family_probs

VERSION = 2
COMPAT = {"gray": ("gray", "white", "black"), "white": ("white", "gray")}
DEFER_S = 2.0
LOSS_SHARE = 0.3
PICK_V2 = {"pick_g1c": ("grounding", "G1", True), "pick_g2c_zero": ("grounding", "G2", True),
           "vlm_low_conf": ("self", "S3", False)}
LOSS_TYPES = ("loss", "loss_view")


def compatible(sentence_family):
    return COMPAT.get(sentence_family, (sentence_family,))


def mismatch_compat(f, sentence_family, rule):
    """G1c: 1 - p(any family compatible with the sentence's). Higher is worse; NaN without features."""
    if f is None or sentence_family is None:
        return np.nan
    p = family_probs(f, rule)
    return 1.0 - float(sum(p[c] for c in compatible(sentence_family)))


def pick_signals(pick, picked_g1c, g2c):
    """The v2 pick check's raw signals: G1c of the picked box, G2c = 0 (no candidate of a compatible colour), S3."""
    from .signals import pick_signals as s3
    return {"pick_g1c": picked_g1c, "pick_g2c_zero": float(g2c == 0), **s3(pick)}


def confirm(initial, alarm_tick, box_present, geometry, tau, dt=0.05, defer_s=DEFER_S, loss_share=LOSS_SHARE):
    """The confirmed type of an alarm at `alarm_tick` whose declared type was `initial`, from the DEFER_S after it
    (needs box_present and the geometry layer score up to alarm_tick + defer ticks)."""
    if initial == "first_pick":
        return initial
    hi = min(len(box_present), alarm_tick + int(round(defer_s / dt)) + 1)
    window = slice(alarm_tick, hi)
    if np.mean(box_present[window]) < loss_share:
        return "loss_view" if geometry is not None and (np.asarray(geometry[window]) >= tau).any() else "loss"
    return "silent" if initial in LOSS_TYPES else initial
