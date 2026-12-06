"""Unified type-specific failure recovery coordinator (initial pick + occlusion + silent switch).

Wraps ShadowV3 (without modifying any frozen monitor/shadow files) to cache the latest causal
in-flight observation row, maintains a pre-failure Lab appearance prototype and healthy-track ring
buffer, and dispatches each failure type to its dedicated causal recovery controller:
  - first_pick        -> Redesignate (colour-filtered VLM re-query, src/car_follow/redesignate.py)
  - loss / loss_view  -> ReacquireV2 (road-corridor, overpass-clearing, 3D + appearance reacquisition)
  - silent            -> SwitchRecover (ray-anchored 3D reset or widened re-ID; safe identity_unknown)
"""
from collections import deque

import numpy as np

from . import appearance, shadow_v3
from .reacquire_v2 import ReacquireV2
from .redesignate import Redesignate
from .switch_recover import SwitchRecover

HISTORY_TICKS = 45       # 2.25 s causal ring buffer of healthy track observations
PROTO_MAX_SAMPLES = 12   # target Lab histograms averaged during early healthy tracking
PROTO_EVERY = 4          # sample every 4 ticks (5 Hz)


class RecoveryShadow(shadow_v3.ShadowV3):
    """ShadowV3 subclass that exposes the latest causal row for recovery without modifying shadow_v3.py."""

    def __init__(self, rule, ticks, family, params=None, act=True, dt=0.05):
        super().__init__(rule, ticks, family, params, act=act, dt=dt)
        self.last_row = None
        self.last_extra_alarm_tick = -1

    def step(self, k, row, rgb):
        super().step(k, row, rgb)
        self.last_row = {
            "k": k,
            "box": np.asarray(row["box"], float).copy(),
            "est_pos": np.asarray(row["est_pos"], float).copy(),
            "target_score": float(row["target_score"]),
            "log_position": np.asarray(row["log_position"], float).copy(),
            "log_yaw": float(row["log_yaw"]),
            "log_pitch": float(row["log_pitch"]),
            "track_id": int(row["track_id"]),
        }
        if self.extra.alarm[k]:
            self.last_extra_alarm_tick = k


class RecoveryCoordinator:
    """Coordinates Redesignate, ReacquireV2 and SwitchRecover inside demo1_eval's responder hook."""

    def __init__(self, sh, family, colour_rule, dt, wmap=None, vlm_model=None, sentence=None,
                 seed=0, threshold=None, enable_redesignate=True, enable_reacquire=True,
                 enable_switch_recover=True):
        self.sh = sh
        self.family = family
        self.colour_rule = colour_rule
        self.dt = dt
        self.redesignate = (Redesignate(vlm_model, sentence, seed, threshold, family, colour_rule, dt)
                            if (enable_redesignate and vlm_model is not None) else None)
        self.reacquire = (ReacquireV2(family, colour_rule, dt, wmap=wmap, vlm_model=vlm_model,
                                      sentence=sentence, seed=seed)
                          if enable_reacquire else None)
        self.switch_rec = (SwitchRecover(family, colour_rule, dt, vlm_model=vlm_model,
                                         sentence=sentence, seed=seed)
                           if enable_switch_recover else None)
        self.history = deque(maxlen=HISTORY_TICKS)
        self._proto_hists = []
        self._z_samples = deque(maxlen=40)
        self.last_healthy_k = None
        self.last_healthy_pos = None
        self.last_healthy_vel = np.zeros(3)
        self.last_healthy_yaw = None

    @property
    def proto_hist(self):
        if not self._proto_hists:
            return None
        return np.median(np.stack(self._proto_hists, axis=0), axis=0)

    @property
    def z_road(self):
        if self._z_samples:
            return float(np.median(self._z_samples))
        if self.last_healthy_pos is not None:
            return float(self.last_healthy_pos[2])
        return 0.0

    def _reset_prototype(self):
        self._proto_hists = []
        self.history.clear()

    def _update_healthy_memory(self, k, rgb, filt):
        sh = self.sh
        row = getattr(sh, "last_row", None)
        if row is None or sh.mon.lock is None or sh.held or sh.alarm_at(row["k"]):
            return
        box = row["box"]
        est = row["est_pos"]
        if not (np.isfinite(box).all() and np.isfinite(est).all() and np.isfinite(row["target_score"])):
            return
        vel = np.zeros(3) if (filt is None or filt.velocity is None) else np.asarray(filt.velocity, float).copy()
        self.last_healthy_k = row["k"]
        self.last_healthy_pos = est.copy()
        self.last_healthy_vel = vel
        self.last_healthy_yaw = filt.yaw if (filt is not None and filt.yaw is not None) else row["log_yaw"]
        self._z_samples.append(float(est[2]))
        self.history.append({
            "k": row["k"], "box": box.copy(), "est_pos": est.copy(), "vel": vel,
            "drone_pos": row["log_position"].copy(), "drone_yaw": row["log_yaw"],
            "drone_pitch": row["log_pitch"],
        })
        if len(self._proto_hists) < PROTO_MAX_SAMPLES and k % PROTO_EVERY == 0:
            _, h = appearance.colour_row(rgb, box, self.colour_rule)
            if np.isfinite(h).all():
                self._proto_hists.append(h)

    def __call__(self, k, bgr, dets, filt):
        """Responder callback for demo1_eval.fly_trial: returns (found_detection_or_None, override_or_None)."""
        sh = self.sh
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        self._update_healthy_memory(k, rgb, filt)

        # 1. Initial designation error -> Redesignate
        if self.redesignate is not None:
            rd = self.redesignate
            found = None
            if rd.state == "idle" and sh.held and sh.kind == "first_pick":
                found = rd.start(k, rgb, bgr, dets)
            elif rd.state == "handoff":
                found = rd.step(k, dets)
            if rd.state == "failed" and sh.held and sh.kind == "first_pick":
                sh.kind = "redesignate_failed"
            if found is not None:
                sh.quiet_until = rd.attempt.release_tick + int(round(2.0 / self.dt))
                sh.relock(k)
                self._reset_prototype()
                return found, None
            if rd.state == "locked" and sh.held and sh.kind == "first_pick" and k >= rd.attempt.release_tick:
                sh.held = False
            if rd.state in ("handoff",):
                return None, None

        # 2. Silent ID switch / drift -> SwitchRecover (acts immediately upon silent alarm)
        if self.switch_rec is not None:
            sr = self.switch_rec
            if sr.state == "widening":
                found, st = sr.step(k, rgb, bgr, dets, sh.last_row)
                if found is not None:
                    sh.held = False
                    sh.quiet_until = k + int(round(5.0 / self.dt))
                    sh.relock(k)
                    return found, None
                if st == "identity_unknown":
                    sh.held, sh.held_at, sh.kind = True, k, "identity_unknown"
                    return None, None
                if st == "failed":
                    sh.held, sh.held_at, sh.kind = True, k, "switch_failed"
                    return None, None
                return None, sr.flight_override(k)

            if sh.held and sh.kind == "silent" and sr.can_trigger(k):
                # Trigger immediately if v3 extra rule fired near held_at (within last 0.5 s)
                extra_hit = (0 <= k - sh.last_extra_alarm_tick <= 10)
                conf = sh.confirmed_at(sh.held_at)
                if extra_hit or conf == "silent":
                    found, st = sr.start(k, rgb, bgr, dets, sh.last_row, list(self.history),
                                         self.z_road, self.proto_hist, extra_alarmed=extra_hit)
                    if found is not None:
                        sh.held = False
                        sh.quiet_until = k + int(round(5.0 / self.dt))
                        sh.relock(k)
                        return found, None
                    if st == "widening":
                        sh.held = False
                        sh.quiet_until = k + int(round((sr.widen_s + 5.0) / self.dt))
                        return None, sr.flight_override(k)
                    if st == "identity_unknown":
                        sh.kind = "identity_unknown"
                        return None, None

        # 3. Confirmed occlusion loss -> ReacquireV2
        if self.reacquire is not None:
            s = self.reacquire
            if s.state in ("idle", "found") and sh.held and sh.kind not in (
                "search_failed", "redesignate_failed", "identity_unknown", "switch_failed"
            ):
                final = sh.confirmed_at(sh.held_at)
                p_ref = self.last_healthy_pos if self.last_healthy_pos is not None else (
                    None if filt is None else filt.position)
                if final in ("loss", "loss_view") and p_ref is not None:
                    v_ref = self.last_healthy_vel if self.last_healthy_pos is not None else (
                        None if filt is None else filt.velocity)
                    s.start(k, p_ref, v_ref, yaw_last=self.last_healthy_yaw, z_road=self.z_road,
                            proto_hist=self.proto_hist, k_last_match=self.last_healthy_k)
                    sh.held = False
                    sh.quiet_until = k + int(round((s.search_s + 5.0) / self.dt))
            if s.state == "searching":
                found = s.step(k, rgb, bgr, dets)
                if found is not None:
                    sh.quiet_until = k + int(round(5.0 / self.dt))
                    sh.relock(k)
                    return found, None
                if s.state == "failed":
                    sh.held, sh.held_at, sh.kind = True, k, "search_failed"
                    return None, None
                return None, s.flight_override(k)

        return None, None

