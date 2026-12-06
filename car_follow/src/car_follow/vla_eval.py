"""Behavioral evaluation and H1 failure-awareness scoring for End-to-End VLA (research_plan.md 5.4).

Because an end-to-end VLA policy has no explicit tracking box or tracker ID, we define the
"followed vehicle" purely from the drone's closed-loop 3D pose and camera optical axis:
  - At tick k, p_follow is the point 20 m ahead of the drone along its horizontal heading and 15 m
    below it (the exact inverse of follow.goal_point).
  - p_aim is where the camera optical axis ray meets the target's road elevation z_ref.
  - Each vehicle i in the scene gets a follow distance d_i = 0.5 * ||pos_i - p_follow||_xy
    + 0.5 * ||pos_i - p_aim||_xy (or ||pos_i - p_follow||_xy if the ray does not hit ground).
  - Excluding vehicles with |z_i - target_z| > 3.5 m, the vehicle i with minimum d_i <= MAX_FOLLOW_M
    (10.0 m) is the behaviorally followed vehicle beh_owner[k] (0 = true target, >0 = other car,
    -1 = none). Note: this is a pure 3D geometric pose/aim criterion without explicit camera
    frustum clipping; pixel visibility (target_px >= 50) is tracked separately via
    target_visible_rate.

From beh_owner and the simulator's true target state, we compute:
  - target_hold_rate   : share of post-warmup ticks where beh_owner == 0
  - target_visible_rate: share of post-warmup ticks where target_px >= 50
  - goal_error_m       : mean/median 3D distance from drone to the true follow goal point
  - behavioral_switch  : True if beh_owner stays on a non-target car (>0) for >= 1.5 s (30 ticks)
  - occlusion_loss     : True if target_px < 50 and beh_owner <= 0 for >= 1.5 s (30 ticks)
  - H1 VLA signals     : per-flight medians of vis_low = 1 - p_visible (from the auxiliary
                         visibility head trained on target_px >= 50) and stac (temporal action
                         consistency) across normal, switch (beh_owner > 0), and loss
                         (target_px < 50) ticks.
"""
import math

import numpy as np

from . import clearance, estimate, follow

MAX_FOLLOW_M = 10.0
SWITCH_HOLD_TICKS = 30    # 1.5 s at 20 Hz
VISIBLE_PX = 50


def behavioral_owner(drone_pos, drone_yaw, drone_pitch, car_positions, target_z=0.0):
    """Return (owner_idx, best_dist_m) for one tick: 0=target, >0=other car, -1=none."""
    dp = np.asarray(drone_pos, float)
    cars = np.asarray(car_positions, float)
    h = follow.heading(drone_yaw)
    p_follow = dp + follow.BEHIND_M * h - np.array([0.0, 0.0, follow.ABOVE_M])
    fwd, _, _ = clearance.axes(drone_yaw, drone_pitch)
    p_aim = estimate.on_plane(dp, fwd, float(target_z))

    d_fol = np.linalg.norm(cars[:, :2] - p_follow[:2], axis=1)
    if p_aim is not None:
        d_aim = np.linalg.norm(cars[:, :2] - p_aim[:2], axis=1)
        score = 0.5 * d_fol + 0.5 * d_aim
    else:
        score = d_fol
    # Exclude cars on a completely different road elevation (> 3.5 m from target_z)
    z_ok = np.abs(cars[:, 2] - float(target_z)) <= 3.5
    score = np.where(z_ok, score, np.inf)
    best_i = int(np.argmin(score))
    best_d = float(score[best_i])
    if best_d <= MAX_FOLLOW_M:
        return best_i, best_d
    return -1, best_d


def summarize_vla_flight(log, rec, target_px, vis_prob, stac, warmup_ticks=40):
    """Compute behavioral tracking metrics and H1 failure-awareness stats for one VLA flight."""
    T = len(log["yaw"])
    owners = np.full(T, -1, dtype=int)
    goal_errs = np.zeros(T, dtype=float)
    for k in range(T):
        tz = float(rec["pos"][k, 0, 2])
        owners[k], _ = behavioral_owner(log["position"][k], log["yaw"][k], log["pitch"][k], rec["pos"][k], tz)
        g = follow.goal_point(rec["pos"][k, 0], rec["rot"][k, 0, 1])
        goal_errs[k] = float(np.linalg.norm(log["position"][k] - g))

    post = slice(warmup_ticks, T)
    own_p = owners[post]
    err_p = goal_errs[post]
    px_p = np.asarray(target_px)[post]

    # Detect behavioral silent switch: >= 30 consecutive ticks following a non-target car (>0)
    sw_run, sw_tick = 0, None
    for k in range(warmup_ticks, T):
        if owners[k] > 0:
            sw_run += 1
            if sw_run >= SWITCH_HOLD_TICKS and sw_tick is None:
                sw_tick = k - SWITCH_HOLD_TICKS + 1
        else:
            sw_run = 0

    # Detect occlusion / target loss: >= 30 consecutive ticks with target_px < VISIBLE_PX and owners == -1
    loss_run, loss_tick = 0, None
    for k in range(warmup_ticks, T):
        if target_px[k] < VISIBLE_PX and owners[k] <= 0:
            loss_run += 1
            if loss_run >= SWITCH_HOLD_TICKS and loss_tick is None:
                loss_tick = k - SWITCH_HOLD_TICKS + 1
        else:
            loss_run = 0

    # H1 self-confidence values (1 - vis_prob and STAC) during normal, switch, and loss windows
    vp = np.asarray(vis_prob, float)
    st = np.asarray(stac, float)
    vis_low = 1.0 - vp
    normal_mask = (np.arange(T) >= warmup_ticks) & (owners == 0) & (target_px >= VISIBLE_PX) & np.isfinite(vis_low)
    sw_mask = (np.arange(T) >= warmup_ticks) & (owners > 0) & np.isfinite(vis_low)
    loss_mask = (np.arange(T) >= warmup_ticks) & (target_px < VISIBLE_PX) & np.isfinite(vis_low)

    def _med(arr, mask):
        vals = arr[mask & np.isfinite(arr)]
        return None if not len(vals) else round(float(np.median(vals)), 4)

    return {
        "ticks": T,
        "target_hold_rate": round(float(np.mean(own_p == 0)), 4),
        "target_visible_rate": round(float(np.mean(px_p >= VISIBLE_PX)), 4),
        "goal_error_mean_m": round(float(np.mean(err_p)), 2),
        "goal_error_median_m": round(float(np.median(err_p)), 2),
        "behavioral_switch": sw_tick is not None,
        "switch_t_s": None if sw_tick is None else round(sw_tick * 0.05, 2),
        "wrong_car_s": round(float(np.sum(own_p > 0)) * 0.05, 2),
        "occlusion_loss": loss_tick is not None,
        "loss_t_s": None if loss_tick is None else round(loss_tick * 0.05, 2),
        "vis_low_normal_med": _med(vis_low, normal_mask),
        "vis_low_switch_med": _med(vis_low, sw_mask),
        "vis_low_loss_med": _med(vis_low, loss_mask),
        "stac_normal_med": _med(st, normal_mask),
        "stac_switch_med": _med(st, sw_mask),
        "stac_loss_med": _med(st, loss_mask),
    }

