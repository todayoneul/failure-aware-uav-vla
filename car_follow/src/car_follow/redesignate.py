"""Re-designation after a first-pick alarm (the demo program's response, docs/demo_app.md 8).

The first-pick alarm says the picked car's colour does not match the sentence (monitor v2's pick check, G1c, outside
the VLM). The VLM's wrong picks are mostly a car of another colour next to the named one (docs/failure_map.md 4.2), and
the VLM is sure of them, so asking it the same question again would repeat the answer. Instead the candidates are
narrowed by the same colour check first, and the VLM chooses among the cars whose colour is compatible with the
sentence (G1c < `COLOUR_MAX`, as the search after a loss uses). The VLM still decides the lane, front or back.

    1. on the alarm (the drone holds), take the detections the first pick could choose from (first_pick
       .candidate_indices), keep those with a compatible colour
    2. none: give up (the drone stays held, 'redesignate_failed')
       one: take it; more: ask the VLM among them (the same prompt, a new shuffle seed)
    3. lock on to the chosen car (carried in the image until it has a world position, as the first pick is); the drone
       hovers for the pick's time budget (first_pick.PICK_DELAY_S) and then follows again

The picked car being the trial's target is scored afterwards from the simulator only (scripts/demo_redesignate_check.py).
Nothing here reads ground truth. One attempt per flight.
"""
from dataclasses import dataclass, field

import numpy as np

from . import colour_check as cc, first_pick, monitor_v2, vlm

COLOUR_MAX = 0.5        # G1c below this is a compatible colour (src/car_follow/reacquire.py uses the same)
SEED_SHIFT = 7919       # the VLM's shuffle seed for the second question: the first pick's seed plus this


@dataclass
class Attempt:
    tick: int
    candidates: int                 # the first pick's candidates on this tick
    compatible: int                 # of them, with a compatible colour
    g1c: list = field(default_factory=list)
    chosen_box: list = None
    log_ratio: float = None
    seconds: float = 0.0
    lock_tick: int = None           # when the chosen car's track was adopted
    release_tick: int = None        # when the drone follows again
    outcome: str = "picking"        # picking, handoff, locked, failed (no compatible car, or the handoff lost it)


class Redesignate:
    def __init__(self, model, sentence, seed, threshold, family, colour_rule, dt, prompt="v2", permutations=3,
                 delay_s=first_pick.PICK_DELAY_S, colour_max=COLOUR_MAX):
        self.model, self.sentence, self.seed, self.threshold = model, sentence, seed + SEED_SHIFT, threshold
        self.family, self.rule, self.dt = family, colour_rule, dt
        self.prompt, self.permutations = prompt, permutations
        self.delay = int(round(delay_s / dt))
        self.colour_max = colour_max
        self.attempt = None
        self.handoff = None

    @property
    def state(self):
        return "idle" if self.attempt is None else self.attempt.outcome

    def compatible(self, rgb, dets, keep):
        """G1c of each candidate and the indices (into dets) of those with a compatible colour."""
        g1c = [monitor_v2.mismatch_compat(cc.box_features(rgb, dets[i].box, self.rule), self.family, self.rule)
               for i in keep]
        ok = [i for i, g in zip(keep, g1c) if np.isfinite(g) and g < self.colour_max]
        return g1c, ok

    def start(self, k, rgb, bgr, dets):
        """The second question, once. Returns the detection to lock on to now (it has a world position), or None
        (none compatible: failed; or carried in the image first: call step on the next ticks)."""
        keep = first_pick.candidate_indices(dets)
        g1c, ok = self.compatible(rgb, dets, keep)
        a = self.attempt = Attempt(k, len(keep), len(ok), [round(float(g), 3) for g in g1c])
        if not ok:
            a.outcome = "failed"
            return None
        if len(ok) == 1:
            top = 0
        else:
            r = vlm.pick(self.model, bgr, [dets[i].box for i in ok], self.sentence, self.permutations, self.prompt,
                         seed=self.seed)
            top, a.log_ratio, a.seconds = r.top, round(float(r.log_ratio), 3), round(float(r.seconds), 3)
        chosen = dets[ok[top]]
        a.chosen_box = [round(float(v), 2) for v in chosen.box]
        if chosen.position is not None:
            return self._locked(k, chosen)
        self.handoff = first_pick.Handoff(chosen.box, self.dt)
        a.outcome = "handoff"
        return None

    def step(self, k, dets):
        """While the chosen car is carried in the image: its detection once it has a world position."""
        if self.state != "handoff":
            return None
        found = self.handoff.step(dets)
        if found is not None:
            self.handoff = None
            return self._locked(k, found)
        if self.handoff.lost:
            self.handoff, self.attempt.outcome = None, "failed"
        return None

    def _locked(self, k, det):
        a = self.attempt
        a.outcome, a.lock_tick = "locked", k
        a.release_tick = a.tick + self.delay if k < a.tick + self.delay else k
        return det

    def record(self):
        return None if self.attempt is None else dict(self.attempt.__dict__)
