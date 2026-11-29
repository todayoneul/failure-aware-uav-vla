"""Stage 4 monitor signals of layers 2 and 3 (docs/monitor_plan.md 4.3, 4.4): what the drone can compute in flight,
worked out from a flight record (the evidence .npz of scripts/demo1_eval.py with the stage 3 flight log).

Rules:
- Causal. The value at tick k uses ticks 0..k only, so the same code gives the same values in flight and on a record
  (tests/test_signals.py cuts records short and compares).
- No ground truth. Only the fields in `MONITOR_KEYS` are read; `monitor_view` drops the rest (owner, share,
  target_px, hidden_by, car_px, target_det_score are labels or the scorer's, never the monitor's).
- Higher is worse for every signal, so that layer and monitor scores can be taken as maxima of ranks. NaN means the
  signal says nothing on that tick (before the lock, or a quantity that does not exist then).

Per-tick signals (arrays of T):
    layer 2, kinematic
        unmatched_s         K1  seconds since the target track was last matched to a detection (0 while matched)
        unmatched_ratio     K1  share of the last 2 s without a matched detection
        innov_ratio         K2  distance from the track's prediction to its matched detection / the gate
        est_jump_m          K2  one-tick jump of the estimate against its constant-velocity prediction (horizontal)
        near_det_m          K3  distance from the prediction to the nearest usable detection
        pred_off_box        K3  1 when the prediction, projected into the image, lies in no detection box, else 0
        box_shape           K4  |log| change of the box's area or aspect against its median over the last 3 s
        tracks_in_gate      K5  other tracks whose predictions lie within the target's gate
        near_ratio          K5  nearest / second-nearest usable detection distance (1: two equally close)
        cross_risk          K6  minus the closest predicted approach (m, constant velocity, 3 s ahead) of any other
                                track; the word-match version needs layer 1's colour check and comes with it
    layer 2, geometry
        depth_out_deg       K7  minus the angle (deg) of the box's bottom-centre ray inside the depth camera's view
                                (positive: outside it, as the target ran out of the depth view in main-024)
        edge_close_px       K8  minus the distance (px) from the box to the nearest image edge
    layer 3, self-confidence
        score_low           S1  1 - mean detection score of the target track over the last 2 s (unmatched ticks
                                count as score 0, and 1 after the track is dropped)
        assoc_cost          S2  maximum over the last 1 s of innov_ratio (unmatched ticks count as 1, the gate)
Pick-time scalars (the first pick, once):
        vlm_low_conf        S3  minus the VLM's log(p1 / p2); -inf with a single candidate (the model is certain)
"""
import math

import numpy as np

from . import clearance, estimate

DT = 0.05
CAMERA = {"width": 960, "height": 540, "fov": 90.0}   # trials.CAMERA (trials.py needs the simulator's module)
DEPTH_CAMERA = clearance.DepthCamera()
SCORE_WINDOW_S = 2.0
UNMATCHED_WINDOW_S = 2.0
ASSOC_WINDOW_S = 1.0
SHAPE_WINDOW_S = 3.0
SHAPE_MIN_TICKS = 10        # matched boxes in the window before the shape signal says anything
CROSS_HORIZON_S = 3.0

# The record fields the monitor may read: perception, tracking, the follow estimate, the depth guard and the drone's
# own pose. Everything else in the evidence is ground truth or scoring.
MONITOR_KEYS = (
    "box", "track_id", "est_pos", "tracks", "detections", "target_score",
    "tgt_pred", "tgt_gate", "tgt_innov", "tgt_near1", "tgt_near2", "tgt_in_gate", "tgt_tracks_in_gate", "tgt_round",
    "det_tick", "det_box", "det_score", "det_pos",
    "trk_tick", "trk_id", "trk_pos", "trk_vel", "trk_since", "trk_matched", "trk_box", "trk_score", "trk_hits",
    "offset", "need_path", "need_los", "los_state", "nearest", "depth_at_target", "target_depth",
    "log_position", "log_velocity", "log_yaw", "log_pitch", "log_t",
)
GROUND_TRUTH_KEYS = ("owner", "share", "target_px", "hidden_by", "car_px", "target_det_score")

# name: (layer, table row in docs/monitor_plan.md, model-agnostic)
SIGNALS = {
    "unmatched_s": ("kinematic", "K1", True),
    "unmatched_ratio": ("kinematic", "K1", True),
    "innov_ratio": ("kinematic", "K2", True),
    "est_jump_m": ("kinematic", "K2", True),
    "near_det_m": ("kinematic", "K3", True),
    "pred_off_box": ("kinematic", "K3", True),
    "box_shape": ("kinematic", "K4", True),
    "tracks_in_gate": ("kinematic", "K5", True),
    "near_ratio": ("kinematic", "K5", True),
    "cross_risk": ("kinematic", "K6", True),
    "depth_out_deg": ("geometry", "K7", True),
    "edge_close_px": ("geometry", "K8", True),
    "score_low": ("self", "S1", False),
    "assoc_cost": ("self", "S2", False),
}
PICK_SIGNALS = {"vlm_low_conf": ("self", "S3", False)}


def monitor_view(record):
    """Only the fields the monitor may read (a dict of arrays)."""
    return {k: np.asarray(record[k]) for k in MONITOR_KEYS if k in record}


def _flat_rows(z, prefix, ticks):
    """Start index of each tick's rows in the flat per-detection ('det') or per-track ('trk') arrays (ticks + 1)."""
    return np.searchsorted(np.asarray(z[f"{prefix}_tick"]), np.arange(ticks + 1))


def _ray(box_px, yaw, pitch, camera=CAMERA):
    """World direction of the ray through an image point (u, v) of the RGB camera (as screen.Camera)."""
    y, p = math.radians(yaw), math.radians(pitch)
    forward = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    right = np.array([-math.sin(y), math.cos(y), 0.0])
    up = np.cross(forward, right)
    focal = camera["width"] / (2.0 * math.tan(math.radians(camera["fov"]) / 2.0))
    u, v = box_px
    return forward + (u - camera["width"] / 2.0) / focal * right - (v - camera["height"] / 2.0) / focal * up


def depth_view_margin_deg(box, yaw, pitch, camera=CAMERA, dcam=DEPTH_CAMERA):
    """Angle (deg) by which the ray through the box's bottom centre lies inside the depth camera's view (negative:
    outside). The depth camera turns with the body's yaw and keeps its mount pitch."""
    d = _ray(((box[0] + box[2]) / 2.0, box[3]), yaw, pitch, camera)
    y, p = math.radians(yaw), math.radians(dcam.mount_pitch)
    forward = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    right = np.array([-math.sin(y), math.cos(y), 0.0])
    up = np.cross(forward, right)
    f = d @ forward
    if f <= 0:
        return -90.0
    half_h = math.radians(dcam.fov) / 2.0
    half_v = math.atan(math.tan(half_h) * dcam.height / dcam.width)
    across = math.atan2(abs(d @ right), f)
    vertical = math.atan2(abs(d @ up), f)
    return math.degrees(min(half_h - across, half_v - vertical))


def project(point, position, yaw, pitch, camera=CAMERA):
    """Pixel (u, v) of a world point in the RGB camera, or None behind it."""
    y, p = math.radians(yaw), math.radians(pitch)
    forward = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    right = np.array([-math.sin(y), math.cos(y), 0.0])
    up = np.cross(forward, right)
    focal = camera["width"] / (2.0 * math.tan(math.radians(camera["fov"]) / 2.0))
    d = np.asarray(point, float) - np.asarray(position, float)
    f = d @ forward
    if f <= 0.1:
        return None
    return (camera["width"] / 2.0 + focal * (d @ right) / f, camera["height"] / 2.0 - focal * (d @ up) / f)


def closest_approach(p_rel, v_rel, horizon_s=CROSS_HORIZON_S):
    """Closest distance (m) of a relative constant-velocity motion within the horizon, and when (s)."""
    vv = float(v_rel @ v_rel)
    t = 0.0 if vv < 1e-9 else min(max(-float(p_rel @ v_rel) / vv, 0.0), horizon_s)
    return float(np.linalg.norm(p_rel + v_rel * t)), t


def flight_signals(record, lock_tick, dt=DT, camera=CAMERA):
    """Per-tick signals of one flight (dict name -> array of T). `lock_tick` is the tick the target's track was
    locked (the pick record's lock_tick), None if never: then every signal is NaN."""
    z = monitor_view(record)
    n = len(z["track_id"])
    out = {name: np.full(n, np.nan) for name in SIGNALS}
    if lock_tick is None:
        return out
    after = np.arange(n) >= lock_tick
    matched = np.isfinite(z["target_score"]) & after
    alive = (z["track_id"] >= 0) & after

    # K1: time since the last matched detection, and the unmatched share of the last 2 s.
    since = np.full(n, np.nan)
    last = None
    for k in range(lock_tick, n):
        if matched[k]:
            last = k
        since[k] = (k - (last if last is not None else lock_tick)) * dt
    out["unmatched_s"] = since
    w2 = int(round(UNMATCHED_WINDOW_S / dt))
    # only ticks since the lock count: before it there was nothing to match
    out["unmatched_ratio"] = np.array([np.mean(~matched[max(lock_tick, k + 1 - w2):k + 1]) if k >= lock_tick
                                       else np.nan for k in range(n)])

    # K2: innovation against the gate, and the estimate's one-tick jump.
    gate = z["tgt_gate"].astype(float)
    innov = z["tgt_innov"].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ir = np.where(matched & np.isfinite(innov) & (gate > 0), innov / gate, np.nan)
    out["innov_ratio"] = ir
    est = z["est_pos"][:, :2].astype(float)
    jump = np.full(n, np.nan)
    for k in range(max(lock_tick, 2), n):
        a, b, c = est[k - 2], est[k - 1], est[k]
        if np.isfinite([a, b, c]).all():
            jump[k] = float(np.linalg.norm(c - (2 * b - a)))
    out["est_jump_m"] = jump

    # K3: nearest usable detection, and whether the projected prediction lies in any box.
    near1 = z["tgt_near1"].astype(float)
    out["near_det_m"] = np.where(alive, near1, np.nan)
    det_rows = _flat_rows(z, "det", n)
    pred = z["tgt_pred"].astype(float)
    off = np.full(n, np.nan)
    zlast = np.nan
    for k in range(n):
        if np.isfinite(z["est_pos"][k, 2]):
            zlast = float(z["est_pos"][k, 2])
        if not alive[k] or not np.isfinite(pred[k]).all() or not np.isfinite(zlast):
            continue
        uv = project((pred[k, 0], pred[k, 1], zlast + estimate.AIM_ABOVE_M), z["log_position"][k], z["log_yaw"][k],
                     z["log_pitch"][k], camera)
        if uv is None:
            continue
        boxes = z["det_box"][det_rows[k]:det_rows[k + 1]]
        inside = any(b[0] <= uv[0] <= b[2] and b[1] <= uv[1] <= b[3] for b in boxes)
        off[k] = 0.0 if inside else 1.0
    out["pred_off_box"] = off

    # K4: the box's area and aspect against their recent median (matched boxes only).
    box = z["box"].astype(float)
    wv = box[:, 2] - box[:, 0]
    hv = box[:, 3] - box[:, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        area, aspect = np.log(wv * hv), np.log(wv / hv)
    shape = np.full(n, np.nan)
    w3 = int(round(SHAPE_WINDOW_S / dt))
    good = matched & np.isfinite(area) & np.isfinite(aspect)
    for k in range(n):
        if not good[k]:
            continue
        lo = max(lock_tick, k - w3)
        past = np.flatnonzero(good[lo:k]) + lo
        if len(past) >= SHAPE_MIN_TICKS:
            shape[k] = max(abs(area[k] - np.median(area[past])), abs(aspect[k] - np.median(aspect[past])))
    out["box_shape"] = shape

    # K5: other tracks in the gate, and how close the second-nearest detection is to the nearest.
    out["tracks_in_gate"] = np.where(alive & np.isfinite(gate), z["tgt_tracks_in_gate"].astype(float), np.nan)
    near2 = z["tgt_near2"].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["near_ratio"] = np.where(alive & np.isfinite(near2) & (near2 > 0), near1 / near2, np.nan)

    # K6: the closest predicted approach of any other track (constant velocity, CROSS_HORIZON_S ahead).
    trk_rows = _flat_rows(z, "trk", n)
    risk = np.full(n, np.nan)
    for k in range(n):
        if not alive[k]:
            continue
        rows = range(trk_rows[k], trk_rows[k + 1])
        tid = z["track_id"][k]
        me = [i for i in rows if z["trk_id"][i] == tid]
        if not me or not np.isfinite(z["trk_pos"][me[0], :2]).all() or not np.isfinite(z["trk_vel"][me[0]]).all():
            continue
        p0, v0 = z["trk_pos"][me[0], :2].astype(float), z["trk_vel"][me[0]].astype(float)
        best = np.inf
        for i in rows:
            if z["trk_id"][i] == tid:
                continue
            p, v = z["trk_pos"][i, :2].astype(float), z["trk_vel"][i].astype(float)
            if np.isfinite(p).all() and np.isfinite(v).all():
                best = min(best, closest_approach(p - p0, v - v0)[0])
        if np.isfinite(best):
            risk[k] = -best
    out["cross_risk"] = risk

    # K7, K8: the box against the depth camera's view and the image edges.
    dep = np.full(n, np.nan)
    edge = np.full(n, np.nan)
    for k in np.flatnonzero(after & np.isfinite(box).all(axis=1)):
        b = box[k]
        dep[k] = -depth_view_margin_deg(b, z["log_yaw"][k], z["log_pitch"][k], camera)
        edge[k] = -min(b[0], b[1], camera["width"] - b[2], camera["height"] - b[3])
    out["depth_out_deg"] = dep
    out["edge_close_px"] = edge

    # S1, S2: the tracker's own confidence.
    score = np.where(matched, z["target_score"].astype(float), 0.0)
    score_low = np.full(n, np.nan)
    for k in range(lock_tick, n):
        lo = max(lock_tick, k + 1 - w2)
        score_low[k] = 1.0 if not alive[k] else 1.0 - float(np.mean(score[lo:k + 1]))
    out["score_low"] = score_low
    cost = np.where(matched, np.nan_to_num(ir, nan=1.0), 1.0)
    w1 = int(round(ASSOC_WINDOW_S / dt))
    assoc = np.full(n, np.nan)
    for k in range(lock_tick, n):
        assoc[k] = float(np.max(cost[max(lock_tick, k + 1 - w1):k + 1]))
    out["assoc_cost"] = assoc
    return out


def pick_signals(pick):
    """The first pick's self-confidence (S3) from its record (None: no pick)."""
    if not pick:
        return {"vlm_low_conf": np.nan}
    if pick.get("candidates", 0) < 2 or pick.get("log_ratio") is None:
        return {"vlm_low_conf": -np.inf}
    return {"vlm_low_conf": -float(pick["log_ratio"])}


def cut(record, upto):
    """The record as it stood at tick `upto` (ticks 0..upto): per-tick arrays cut, flat arrays filtered. For the
    causality checks."""
    z = monitor_view(record)
    n = len(z["track_id"])
    out = {}
    for k, v in z.items():
        if k.startswith("det_") or k.startswith("trk_"):
            keep = np.asarray(z[f"{k[:3]}_tick"]) <= upto
            out[k] = v[keep]
        elif len(v) == n:
            out[k] = v[:upto + 1]
        else:
            out[k] = v
    return out
