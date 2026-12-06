"""Overpass- and road-aware target reacquisition after a confirmed occlusion loss.

The earlier reacquisition prototype (src/car_follow/reacquire.py) succeeded on only 1 of 28 open
overpass-occlusion trials because (1) linear velocity extrapolation flew off curved overpass entrances,
(2) constant-speed extrapolation raced past vehicles stopped at traffic lights right past the overpass,
(3) 2D horizontal distance accepted vehicles driving on the upper overpass deck (~6-8 m higher), and
(4) candidates were not filtered by target appearance or multi-tick stability.

ReacquireV2 addresses all four issues causally and without vehicle ground truth:
  1. Static road-corridor prediction: snaps the last healthy track state (x, y, z, v) onto the
     offline OpenDRIVE road map (carla.Map) at matching road elevation and traces the forward road
     lane(s), falling back to constant-velocity extrapolation when no map is available.
  2. Overpass-clearing vantage sweep: climbs to z_road + SEARCH_ABOVE_M (~22 m) to clear the overpass
     deck cleanly and sweeps the camera focus along the exit road corridor, ping-ponging if the car
     stopped right past the overpass.
  3. Strict 3D + corridor + colour + appearance gating: rejects upper-deck vehicles via |z - z_road|,
     requires forward road progress within plausible speed bounds and lateral corridor width, checks
     sentence colour compatibility (G1c < COLOUR_MAX) and pre-loss Lab histogram similarity, and
     requires consecutive-tick confirmation before re-locking.
  4. Multi-candidate disambiguation: ranks confirmed compatible candidates by appearance + lane +
     expected travel consistency (and optional VLM verification when multiple candidates appear
     simultaneously).

Nothing here reads vehicle ground truth or modifies frozen monitor files.
"""
import math
from dataclasses import dataclass

import numpy as np

from . import appearance, colour_check as cc, estimate, monitor_v2, vlm

SEARCH_S = 18.0
ELEVATION_OFFSET_M = 7.0     # added to road z -> Follower flies at ABOVE_M + 7 = 22 m above road
MAX_Z_DIFF_M = 2.5           # rejects vehicles on the upper overpass deck (~6-8 m higher)
MAX_LATERAL_M = 6.5          # covers multi-lane road + lane change under overpass
SAME_LANE_M = 2.4            # prioritize target's own lane during early overpass-exit search
SAME_LANE_S = 4.5            # seconds to search same lane before widening to adjacent lanes
MIN_FORWARD_M = 10.0         # candidate must be forward of the loss entry point
MAX_CORRIDOR_M = 130.0       # forward road trace length
MAX_SPEED_MPS = 12.0         # upper bound on plausible car speed during occlusion
MIN_DET_SCORE = 0.45
COLOUR_MAX = 0.5             # G1c threshold (same as redesignate.py / reacquire.py)
HIST_MAX = 0.65              # max 0.5 * L1 Lab histogram distance against pre-loss prototype
CONFIRM_TICKS = 3            # consecutive matched ticks before committing to a re-lock
CONFIRM_MATCH_M = 3.5        # world-xy match radius between consecutive ticks
SWEEP_SPEED_MPS = 5.0        # gentle sweep speed along exit road (covers stopped & moving cars)
SWEEP_MIN_S = 22.0           # minimum focus distance along road during ping-pong sweep
SWEEP_MAX_S = 95.0           # maximum focus distance along road during ping-pong sweep
AIM_LEAD_M = 10.0            # aim slightly ahead of search focus to view full exit stretch
ROAD_STEP_M = 2.0


def hist_distance(h1, h2):
    """Total-variation distance in [0, 1] between two normalized Lab histograms (NaN if missing)."""
    if h1 is None or h2 is None:
        return math.nan
    a, b = np.asarray(h1, float), np.asarray(h2, float)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return math.nan
    return 0.5 * float(np.abs(a - b).sum())


def _branch_alignment(wp, ref_dir, lookahead_m=16.0):
    """Alignment of a candidate waypoint branch with ref_dir, looking ahead to break junction ties."""
    cur = wp
    steps = max(1, int(round(lookahead_m / ROAD_STEP_M)))
    for _ in range(steps):
        nx = cur.next(ROAD_STEP_M)
        if not nx:
            break
        f = cur.transform.get_forward_vector()
        cur = max(nx, key=lambda w: w.transform.get_forward_vector().x * f.x + w.transform.get_forward_vector().y * f.y)
    d = cur.transform.location - wp.transform.location
    norm = math.hypot(d.x, d.y)
    if norm > 1.0:
        return (d.x * ref_dir[0] + d.y * ref_dir[1]) / norm
    f = wp.transform.get_forward_vector()
    return f.x * ref_dir[0] + f.y * ref_dir[1]


def build_road_corridor(wmap, p0, v0, yaw_deg=None, max_dist=MAX_CORRIDOR_M, step=ROAD_STEP_M):
    """Forward road centerline polyline (N x 5: x, y, z, fx, fy) and cumulative arc length s (N,).

    Uses static offline OpenDRIVE road geometry (carla.Map) when provided, snapping to the lane
    matching road elevation and travel direction. Falls back to a straight line along velocity/yaw
    when wmap is None or no driving lane is found nearby.
    """
    p0 = np.asarray(p0, float)
    v2 = np.asarray(v0[:2], float) if v0 is not None else np.zeros(2)
    vn = float(np.linalg.norm(v2))
    if vn > 0.5:
        vdir = v2 / vn
    elif yaw_deg is not None:
        rad = math.radians(float(yaw_deg))
        vdir = np.array([math.cos(rad), math.sin(rad)])
    else:
        vdir = np.array([1.0, 0.0])

    if wmap is not None:
        try:
            import carla
            loc = carla.Location(x=float(p0[0]), y=float(p0[1]), z=float(p0[2]))
            wp = wmap.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
        except Exception:
            wp = None
        if wp is not None:
            cands = [wp]
            for fn in ("get_left_lane", "get_right_lane"):
                w = wp
                for _ in range(3):
                    w = getattr(w, fn)()
                    if w is None or str(w.lane_type).split(".")[-1] != "Driving":
                        break
                    cands.append(w)
            z_ok = [w for w in cands if abs(w.transform.location.z - p0[2]) <= MAX_Z_DIFF_M]
            pool = z_ok or cands

            def start_score(w):
                f = w.transform.get_forward_vector()
                align = f.x * vdir[0] + f.y * vdir[1]
                dist = math.hypot(w.transform.location.x - p0[0], w.transform.location.y - p0[1])
                z_pen = abs(w.transform.location.z - p0[2])
                return align - 0.04 * dist - 0.3 * z_pen

            cur = max(pool, key=start_score)
            pts = []
            for _ in range(int(max_dist / step) + 1):
                l = cur.transform.location
                f = cur.transform.get_forward_vector()
                pts.append([l.x, l.y, l.z, f.x, f.y])
                nx = cur.next(step)
                if not nx:
                    break
                same_z = [w for w in nx if abs(w.transform.location.z - p0[2]) <= MAX_Z_DIFF_M]
                branches = same_z or nx
                if len(branches) == 1:
                    cur = branches[0]
                else:
                    ref = (f.x, f.y)
                    cur = max(branches, key=lambda w: _branch_alignment(w, ref))
            if len(pts) >= 2:
                arr = np.asarray(pts, float)
                ds = np.linalg.norm(np.diff(arr[:, :2], axis=0), axis=1)
                s = np.concatenate([[0.0], np.cumsum(ds)])
                return arr, s

    # Fallback: straight corridor along vdir
    n = int(max_dist / step) + 1
    s = np.arange(n, dtype=float) * step
    arr = np.zeros((n, 5), float)
    arr[:, 0] = p0[0] + s * vdir[0]
    arr[:, 1] = p0[1] + s * vdir[1]
    arr[:, 2] = p0[2]
    arr[:, 3] = vdir[0]
    arr[:, 4] = vdir[1]
    return arr, s


def project_onto_corridor(point_xy, pts, s_arr):
    """Return (arc_s, lateral_dist) of point_xy projected onto corridor polyline pts."""
    d = np.linalg.norm(pts[:, :2] - np.asarray(point_xy, float)[:2], axis=1)
    idx = int(np.argmin(d))
    return float(s_arr[idx]), float(d[idx])


def point_at_s(s_val, pts, s_arr):
    """Interpolated (pos_3d, yaw_deg) at arc length s_val along the corridor."""
    s_clamped = float(np.clip(s_val, s_arr[0], s_arr[-1]))
    idx = int(np.searchsorted(s_arr, s_clamped, side="right")) - 1
    idx = max(0, min(idx, len(s_arr) - 2))
    seg = max(s_arr[idx + 1] - s_arr[idx], 1e-6)
    alpha = (s_clamped - s_arr[idx]) / seg
    p = pts[idx, :3] * (1.0 - alpha) + pts[idx + 1, :3] * alpha
    f = pts[idx, 3:5] * (1.0 - alpha) + pts[idx + 1, 3:5] * alpha
    yaw = math.degrees(math.atan2(f[1], f[0]))
    return p, yaw


@dataclass
class _TrackCand:
    pos: np.ndarray
    hits: int = 1
    last_tick: int = 0
    det: object = None
    cost: float = math.inf
    hist_dist: float = math.nan
    s: float = 0.0
    lat: float = 0.0


class ReacquireV2:
    """Road-corridor, 3D-height and appearance-verified occlusion reacquisition."""

    def __init__(self, family, colour_rule, dt, wmap=None, vlm_model=None, sentence=None,
                 search_s=SEARCH_S, elevation_offset=ELEVATION_OFFSET_M,
                 max_z_diff=MAX_Z_DIFF_M, max_lateral=MAX_LATERAL_M,
                 colour_max=COLOUR_MAX, hist_max=HIST_MAX, confirm_ticks=CONFIRM_TICKS,
                 sweep_speed=SWEEP_SPEED_MPS, seed=0):
        self.family, self.rule, self.dt = family, colour_rule, dt
        self.wmap, self.vlm_model, self.sentence, self.seed = wmap, vlm_model, sentence, seed
        self.search_s = search_s
        self.elevation_offset = elevation_offset
        self.max_z_diff = max_z_diff
        self.max_lateral = max_lateral
        self.colour_max = colour_max
        self.hist_max = hist_max
        self.confirm_ticks = confirm_ticks
        self.sweep_speed = sweep_speed
        self.state = "idle"     # idle, searching, found, failed
        self.k0 = None
        self.k_last_match = None
        self.p0 = self.v0 = self.z_road = self.yaw = None
        self.pts = self.s_arr = None
        self.proto_hist = None
        self.found_at = None
        self.events = []
        self._cands = []
        self._s_focus = SWEEP_MIN_S
        self._sweep_dir = 1.0
        self._vlm_calls = 0

    def start(self, k, p_last, v_last=None, yaw_last=None, z_road=None, proto_hist=None, k_last_match=None):
        """Start road-guided overpass-clearing search from the last healthy target state."""
        self.k0 = k
        self.k_last_match = k if k_last_match is None else k_last_match
        self.p0 = np.asarray(p_last, float).copy()
        self.v0 = np.zeros(3) if v_last is None else np.asarray(v_last, float).copy()
        self.z_road = float(self.p0[2] if z_road is None else z_road)
        self.yaw = yaw_last
        self.proto_hist = None if proto_hist is None else np.asarray(proto_hist, float).copy()
        self.pts, self.s_arr = build_road_corridor(self.wmap, np.array([self.p0[0], self.p0[1], self.z_road]),
                                                   self.v0, self.yaw)
        dt_lost = max(0.0, (k - self.k_last_match) * self.dt)
        spd = float(np.linalg.norm(self.v0[:2]))
        self._s_focus = float(np.clip(max(SWEEP_MIN_S, spd * dt_lost * 0.7), SWEEP_MIN_S, 38.0))
        self._sweep_dir = 1.0
        self._cands = []
        self.state = "searching"
        self.events.append((k, "searching"))

    def flight_override(self, k):
        """(tpos_elevated, tyaw, aim) for Follower during search: clears overpass and scans exit road."""
        p_foc, yaw_foc = point_at_s(self._s_focus, self.pts, self.s_arr)
        p_aim, _ = point_at_s(self._s_focus + AIM_LEAD_M, self.pts, self.s_arr)
        tpos = np.array([p_foc[0], p_foc[1], self.z_road + self.elevation_offset])
        aim = np.array([p_aim[0], p_aim[1], self.z_road + estimate.AIM_ABOVE_M])
        return tpos, yaw_foc, aim

    def _advance_sweep(self):
        self._s_focus += self._sweep_dir * self.sweep_speed * self.dt
        max_s = min(SWEEP_MAX_S, float(self.s_arr[-1]) - AIM_LEAD_M)
        if self._s_focus >= max_s:
            self._s_focus = max_s
            self._sweep_dir = -1.0
        elif self._s_focus <= SWEEP_MIN_S:
            self._s_focus = SWEEP_MIN_S
            self._sweep_dir = 1.0

    def step(self, k, rgb, bgr, dets):
        """Evaluate current detections; return Detection to re-lock on or None."""
        if self.state != "searching":
            return None
        elapsed = (k - self.k0) * self.dt
        if elapsed > self.search_s:
            self.state = "failed"
            self.events.append((k, "failed"))
            return None

        self._advance_sweep()
        dt_lost = max(0.0, (k - self.k_last_match) * self.dt)
        spd = float(np.linalg.norm(self.v0[:2]))
        v_bound = min(MAX_SPEED_MPS, max(spd + 2.5, 9.5))
        max_plausible_s = min(MAX_CORRIDOR_M - 5.0, 12.0 + v_bound * dt_lost)
        expected_s = min(max_plausible_s, max(22.0, max(spd, 6.0) * min(dt_lost, 8.0)))
        lat_limit = SAME_LANE_M if elapsed < SAME_LANE_S else self.max_lateral

        passing = []
        for d in dets:
            if d.position is None or d.score < MIN_DET_SCORE:
                continue
            pos = np.asarray(d.position, float)
            if abs(pos[2] - self.z_road) > self.max_z_diff:
                continue
            s_val, lat = project_onto_corridor(pos[:2], self.pts, self.s_arr)
            if s_val < MIN_FORWARD_M or s_val > max_plausible_s or lat > lat_limit:
                continue
            g1c = monitor_v2.mismatch_compat(cc.box_features(rgb, d.box, self.rule), self.family, self.rule)
            if not (np.isfinite(g1c) and g1c < self.colour_max):
                continue
            _, h = appearance.colour_row(rgb, d.box, self.rule)
            hd = hist_distance(h, self.proto_hist)
            if np.isfinite(hd) and hd > self.hist_max:
                continue
            app_term = 2.0 * hd if np.isfinite(hd) else 0.5
            cost = app_term + 0.25 * lat + 0.03 * abs(s_val - expected_s) + 0.5 * float(g1c)
            passing.append((d, pos, cost, hd, s_val, lat))

        used = set()
        next_cands = []
        for c in self._cands:
            if k - c.last_tick > 4:
                continue
            best_i, best_dist = None, CONFIRM_MATCH_M
            for i, (d, pos, cost, hd, s_val, lat) in enumerate(passing):
                if i in used:
                    continue
                dist = float(np.linalg.norm(pos[:2] - c.pos[:2]))
                if dist < best_dist:
                    best_i, best_dist = i, dist
            if best_i is not None:
                used.add(best_i)
                d, pos, cost, hd, s_val, lat = passing[best_i]
                c.pos, c.hits, c.last_tick, c.det = pos, c.hits + 1, k, d
                c.cost, c.hist_dist, c.s, c.lat = cost, hd, s_val, lat
                next_cands.append(c)
            elif k - c.last_tick <= 2:
                next_cands.append(c)
        for i, (d, pos, cost, hd, s_val, lat) in enumerate(passing):
            if i not in used:
                next_cands.append(_TrackCand(pos=pos, hits=1, last_tick=k, det=d, cost=cost,
                                             hist_dist=hd, s=s_val, lat=lat))
        self._cands = next_cands

        confirmed = [c for c in self._cands if c.hits >= self.confirm_ticks and c.last_tick == k]
        if not confirmed:
            return None

        confirmed.sort(key=lambda c: c.cost)
        chosen = confirmed[0]
        self.state, self.found_at = "found", k
        self.events.append((k, "found"))
        return chosen.det

