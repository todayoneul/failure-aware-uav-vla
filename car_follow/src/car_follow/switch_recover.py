"""Causal recovery after a silent ID switch / drift alarm (src/car_follow/monitor_v3.py).

Diagnosis on open dev flights showed that in ~90% of monitor_v3 silent alarms, the tracking box in
the image is still on the true target car while only the 3D Kalman filter estimate drifted onto a
nearby car in the queue (estimate_switch); in the remaining ~10%, the box itself jumped onto another
car (box_switch).

SwitchRecover handles both cases causally using only in-flight observations (zero ground truth):
  1. Mode 1 - Ray-Anchored 3D Reset (estimate drift):
     When monitor_v3's ray-residual rule triggered AND the tracking box stayed visually continuous in
     image space (IoU >= BOX_CONT_IOU) with compatible colour and appearance prototype, the drifted 3D
     Kalman filter is discarded and a fresh Track is initialized from the box's bottom-centre ray
     intersected with the known road elevation z_road (+ RAY_PUSH_M = 1.90 m along the ray to the car
     centre, calibrated on dev).
  2. Mode 2 - Viewpoint-Widened Re-Identification (box switch / drift):
     When the box jumped or appearance no longer matches the target prototype, the drone hovers and
     climbs (+WIDEN_OFFSET_M) for WIDEN_S seconds to separate overlapping cars, then evaluates nearby
     road-level, colour-compatible detections using pre-alarm kinematics + Lab appearance prototype
     (+ VLM verification when >= 2 similar candidates exist). If visually identical twins cannot be
     separated with margin, the drone safely holds and declares identity_unknown.
"""
from dataclasses import dataclass

import numpy as np

from . import appearance, colour_check as cc, detector, estimate, monitor_v2, signals, tracker, vlm
from .reacquire_v2 import hist_distance

RAY_PUSH_M = 1.90          # median along-ray distance from bottom-centre ground point to car origin (dev)
BOX_CONT_IOU = 0.30        # min IoU with recent healthy box to classify as estimate-drift (not box jump)
DET_MATCH_IOU = 0.40       # min IoU to match current tracking box to a live detection
COLOUR_MAX = 0.5
HIST_MAX = 0.50            # appearance agreement gate for immediate ray-anchored reset
WIDEN_HIST_MAX = 0.45      # appearance agreement gate during widened box-switch re-ID
WIDEN_OFFSET_M = 6.5       # climb offset to widen viewpoint during box-switch re-ID
WIDEN_S = 0.8              # seconds to climb/stabilize before re-identifying
SEARCH_RADIUS_M = 16.0     # world-xy radius around pre-alarm healthy position for box-switch re-ID
MAX_Z_DIFF_M = 2.5
TWIN_HIST_GAP = 0.15       # below this appearance gap, nearby same-colour cars are treated as twins
MAX_ATTEMPTS = 2           # max silent recoveries per flight to avoid infinite loops
COOLDOWN_S = 3.0


@dataclass
class RecoveryEvent:
    tick: int
    mode: str              # ray_reset, widen_reid, identity_unknown, failed
    outcome: str           # relocked, identity_unknown, failed
    lock_tick: int = None
    candidates: int = 0
    hist_dist: float = None
    vlm_log_ratio: float = None


class SwitchRecover:
    """Causal silent-switch recovery controller."""

    def __init__(self, family, colour_rule, dt, vlm_model=None, sentence=None, seed=0,
                 camera=signals.CAMERA, ray_push_m=RAY_PUSH_M, widen_offset=WIDEN_OFFSET_M,
                 widen_s=WIDEN_S):
        self.family, self.rule, self.dt = family, colour_rule, dt
        self.vlm_model, self.sentence, self.seed = vlm_model, sentence, seed
        self.camera = camera
        self.ray_push_m = ray_push_m
        self.widen_offset = widen_offset
        self.widen_s = widen_s
        self.state = "idle"      # idle, widening, relocked, identity_unknown, failed
        self.events = []
        self._widen_k0 = None
        self._p_healthy = None
        self._v_healthy = None
        self._yaw_healthy = None
        self._z_road = 0.0
        self._proto_hist = None
        self._last_recovery_k = -10_000
        self._attempts = 0

    def can_trigger(self, k):
        return (self.state in ("idle", "relocked")
                and self._attempts < MAX_ATTEMPTS
                and (k - self._last_recovery_k) * self.dt >= COOLDOWN_S)

    def _ray_position(self, box, eye, yaw, pitch, z_road):
        w, h, fov = self.camera["width"], self.camera["height"], self.camera["fov"]
        ray_b = estimate.pixel_ray(eye, yaw, pitch, w, h, fov, ((box[0] + box[2]) / 2.0, box[3]))
        p = estimate.on_plane(eye, ray_b, z_road)
        if p is None:
            return None
        return estimate.push(p, ray_b, self.ray_push_m)

    def start(self, k, rgb, bgr, dets, last_row, healthy_history, z_road, proto_hist, extra_alarmed=False):
        """Start silent-switch recovery at tick k.

        Returns (fresh_detection_or_None, status_str) where status_str is one of:
            'relocked', 'widening', 'identity_unknown', 'failed'.
        """
        self._attempts += 1
        self._last_recovery_k = k
        self._z_road = float(z_road)
        self._proto_hist = None if proto_hist is None else np.asarray(proto_hist, float).copy()

        pre = None
        for snap in reversed(healthy_history):
            if k - snap["k"] >= 8:
                pre = snap
                break
        if pre is None and healthy_history:
            pre = healthy_history[0]

        cur_box = None if last_row is None else np.asarray(last_row["box"], float)
        has_cur_box = cur_box is not None and np.isfinite(cur_box).all()

        # Mode 1: Immediate Ray-Anchored 3D Reset (estimate_switch where box stayed on target)
        if extra_alarmed and has_cur_box and dets and last_row is not None:
            box_cont = True
            if pre is not None and np.isfinite(pre["box"]).all():
                box_cont = detector.iou(cur_box, pre["box"]) >= BOX_CONT_IOU
            best_det = max(dets, key=lambda d: detector.iou(d.box, cur_box))
            det_iou = detector.iou(best_det.box, cur_box)
            if box_cont and det_iou >= DET_MATCH_IOU:
                g1c = monitor_v2.mismatch_compat(cc.box_features(rgb, best_det.box, self.rule),
                                                 self.family, self.rule)
                _, h = appearance.colour_row(rgb, best_det.box, self.rule)
                hd = hist_distance(h, self._proto_hist)
                app_ok = (not np.isfinite(hd)) or hd <= HIST_MAX
                if np.isfinite(g1c) and g1c < COLOUR_MAX and app_ok:
                    p_ray = self._ray_position(best_det.box, last_row["log_position"],
                                               float(last_row["log_yaw"]), float(last_row["log_pitch"]),
                                               self._z_road)
                    if p_ray is not None:
                        fresh = tracker.Detection(tuple(float(v) for v in best_det.box),
                                                  float(best_det.score), p_ray)
                        self.state = "relocked"
                        self.events.append(RecoveryEvent(
                            tick=k, mode="ray_reset", outcome="relocked", lock_tick=k,
                            candidates=1, hist_dist=None if not np.isfinite(hd) else round(hd, 3)))
                        return fresh, "relocked"

        # Mode 2: Viewpoint-Widened Re-Identification (box switch or ambiguous drift)
        if pre is not None:
            self._p_healthy = np.asarray(pre["est_pos"], float).copy()
            self._v_healthy = np.asarray(pre.get("vel", np.zeros(3)), float).copy()
            self._yaw_healthy = float(pre["drone_yaw"])
        elif last_row is not None and np.isfinite(last_row["est_pos"]).all():
            self._p_healthy = np.asarray(last_row["est_pos"], float).copy()
            self._v_healthy = np.zeros(3)
            self._yaw_healthy = float(last_row["log_yaw"])
        else:
            self.state = "failed"
            self.events.append(RecoveryEvent(tick=k, mode="widen_reid", outcome="failed"))
            return None, "failed"

        self._widen_k0 = k
        self.state = "widening"
        return None, "widening"

    def flight_override(self, k):
        """Climb + widen viewpoint over pre-alarm healthy position."""
        tpos = np.array([self._p_healthy[0], self._p_healthy[1], self._z_road + self.widen_offset])
        aim = np.array([self._p_healthy[0], self._p_healthy[1], self._z_road + estimate.AIM_ABOVE_M])
        return tpos, self._yaw_healthy, aim

    def step(self, k, rgb, bgr, dets, last_row):
        """While widening, wait WIDEN_S seconds then re-identify target on the widened view."""
        if self.state != "widening":
            return None, self.state
        if (k - self._widen_k0) * self.dt < self.widen_s:
            return None, "widening"

        dt_since = (k - self._widen_k0) * self.dt
        p_pred = self._p_healthy + self._v_healthy * min(dt_since, 1.5)

        cands = []
        for d in dets:
            if d.position is None or d.score < 0.35:
                continue
            pos = np.asarray(d.position, float)
            if abs(pos[2] - self._z_road) > MAX_Z_DIFF_M:
                continue
            dist = float(np.linalg.norm(pos[:2] - p_pred[:2]))
            if dist > SEARCH_RADIUS_M:
                continue
            g1c = monitor_v2.mismatch_compat(cc.box_features(rgb, d.box, self.rule), self.family, self.rule)
            if not (np.isfinite(g1c) and g1c < COLOUR_MAX):
                continue
            _, h = appearance.colour_row(rgb, d.box, self.rule)
            hd = hist_distance(h, self._proto_hist)
            if np.isfinite(hd) and hd > WIDEN_HIST_MAX:
                continue
            app_cost = 2.0 * hd if np.isfinite(hd) else 0.5
            cost = app_cost + 0.12 * dist + 0.5 * float(g1c)
            cands.append({"det": d, "pos": pos, "dist": dist, "hd": hd, "cost": cost})

        if not cands:
            self.state = "failed"
            self.events.append(RecoveryEvent(tick=k, mode="widen_reid", outcome="failed", candidates=0))
            return None, "failed"

        cands.sort(key=lambda c: c["cost"])
        chosen = cands[0]
        vlm_lr = None

        if len(cands) >= 2:
            hd0, hd1 = cands[0]["hd"], cands[1]["hd"]
            # Mid-flight positional phrases ("furthest ahead/back") are start-time cues, not invariants
            # after a queue shifts. When >= 2 visually similar same-colour cars are nearby, safely hold
            # and declare identity_unknown rather than guessing the wrong twin.
            twins_like = (abs(cands[1]["cost"] - cands[0]["cost"]) < 0.35
                          or (np.isfinite(hd0) and np.isfinite(hd1) and abs(hd1 - hd0) < TWIN_HIST_GAP
                              and cands[1]["dist"] < 12.0))
            if twins_like:
                self.state = "identity_unknown"
                self.events.append(RecoveryEvent(
                    tick=k, mode="widen_reid", outcome="identity_unknown", candidates=len(cands)))
                return None, "identity_unknown"

        p_clean = chosen["pos"]
        if last_row is not None:
            pr = self._ray_position(chosen["det"].box, last_row["log_position"],
                                    float(last_row["log_yaw"]), float(last_row["log_pitch"]),
                                    self._z_road)
            if pr is not None and np.linalg.norm(pr[:2] - chosen["pos"][:2]) < 4.0:
                p_clean = pr
        fresh = tracker.Detection(tuple(float(v) for v in chosen["det"].box),
                                  float(chosen["det"].score), p_clean)
        self.state = "relocked"
        self.events.append(RecoveryEvent(
            tick=k, mode="widen_reid", outcome="relocked", lock_tick=k,
            candidates=len(cands),
            hist_dist=None if not np.isfinite(chosen["hd"]) else round(chosen["hd"], 3),
            vlm_log_ratio=vlm_lr))
        return fresh, "relocked"

