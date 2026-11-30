"""The three-layer failure monitor (docs/monitor_plan.md 4): layer 1 signals from the box images, rank scores fitted
on normal ticks only, layer and monitor scores, the alarm rule and the declared failure type. Pure numpy; the same
code runs on a flight record and, tick by tick, in flight.

Layer 1 (grounding, VLM-independent), from the per-box features of scripts/render_evidence.py (in flight: computed
from the camera image on the spot):
    g1_colour     G1  1 - p(sentence's colour family) of the tracking box (colour_check), median of the last 1 s
    g3_app        G3  1 - cosine between the tracking box's DINOv2 features (RF-DETR-Small's encoder) and the
                      prototype: their mean over the first PROTO_S after the lock, then frozen
    g3_hist       G3  Hellinger distance between the box's Lab histogram and its prototype (same rule)
    g4_matches    G4  boxes on screen whose colour is the sentence's family (more: harder to keep apart)
Layer 2 (kinematic and geometric) and layer 3 (self-confidence) come from src/car_follow/signals.py.

Pick check (once, at the lock): G1 of the picked box, G2 (pick candidates of the sentence's colour; 0 means the
pick cannot be verified) and S3 (the VLM's -log(p1/p2)).

Fusion (monitor_plan 4.5). Each chosen signal x becomes u = F(x), the share of the fit flights' normal-stretch ticks
below it (NaN -> 0). A layer's score is the max u of its chosen signals; the monitor's is the max over layers. The
pick check's score u_pick (max of its chosen pick signals' u over the right picks of the fit flights, and 1 when G2 is
0 and G2 is chosen) is added at the lock tick. The alarm fires when the score is at or above tau for k ticks in a row
(the pick check fires on its own tick). tau is set later on the sealed calibration list; the dev tau of stage 4 is set
on the open fit flights at a 10% per-flight false-alarm rate.
"""
import numpy as np

from . import colour_check as cc
from .signals import DT, SIGNALS

PROTO_S = 2.0
G1_SMOOTH_S = 1.0
HOLD_TICKS = 3                      # appearance features come at 5 Hz: hold the last value for the 3 ticks between
LAYER1 = {"g1_colour": ("grounding", "G1", True), "g3_app": ("grounding", "G3", True),
          "g3_hist": ("grounding", "G3", True), "g4_matches": ("grounding", "G4", True)}
ALL_SIGNALS = {**LAYER1, **SIGNALS}
PICK = {"pick_g1": ("grounding", "G1", True), "pick_g2_zero": ("grounding", "G2", True),
        "vlm_low_conf": ("self", "S3", False)}
LAYERS = ("grounding", "kinematic", "self")


def _features(row):
    light, chroma, hue = (float(v) for v in row)
    if not np.isfinite(light):
        return None
    return {"light": light, "chroma": chroma, "hue": None if not np.isfinite(hue) else hue}


def _hold(v, ticks):
    out = v.copy()
    last, age = np.nan, ticks + 1
    for i in range(len(v)):
        if np.isfinite(v[i]):
            last, age = v[i], 0
        else:
            age += 1
            if age <= ticks:
                out[i] = last
    return out


def layer1_signals(render, det_tick, family, colour_rule, lock_tick, n, dt=DT):
    """Per-tick layer 1 signals (all NaN before the lock or without a lock)."""
    out = {k: np.full(n, np.nan) for k in LAYER1}
    if lock_tick is None or family is None:
        return out
    g1 = np.full(n, np.nan)
    for k in range(lock_tick, n):
        f = _features(render["tgt_colour"][k])
        if f is not None:
            g1[k] = cc.mismatch(f, family, colour_rule)
    w = int(round(G1_SMOOTH_S / dt))
    for k in range(lock_tick, n):
        seg = g1[max(lock_tick, k - w + 1):k + 1]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            out["g1_colour"][k] = float(np.median(seg))
    proto_end = lock_tick + int(round(PROTO_S / dt))
    app, hist = render["tgt_app"].astype(np.float64), render["tgt_hist"].astype(np.float64)
    if app.shape[1]:
        sel = [k for k in range(lock_tick, min(proto_end, n)) if np.isfinite(app[k]).all()]
        if len(sel) >= 3:
            proto = app[sel].mean(0)
            proto /= np.linalg.norm(proto)
            raw = np.full(n, np.nan)
            for k in range(proto_end, n):
                if np.isfinite(app[k]).all():
                    raw[k] = 1.0 - float(app[k] @ proto / max(np.linalg.norm(app[k]), 1e-9))
            out["g3_app"] = _hold(raw, HOLD_TICKS)
    sel = [k for k in range(lock_tick, min(proto_end, n)) if np.isfinite(hist[k]).all()]
    if len(sel) >= 3:
        proto = hist[sel].mean(0)
        for k in range(proto_end, n):
            if np.isfinite(hist[k]).all():
                out["g3_hist"][k] = float(np.sqrt(max(0.0, 1.0 - np.sqrt(hist[k] * proto).sum())))
    dcol = render["det_colour"]
    for k in range(lock_tick, n):
        idx = np.flatnonzero(det_tick == k)
        out["g4_matches"][k] = float(sum(cc.family(_features(dcol[i]), colour_rule) == family
                                         for i in idx if _features(dcol[i]) is not None))
    return out


class Layer1Stream:
    """layer1_signals tick by tick (same formulas; tests/test_monitor.py checks equality). `step(k, tgt_colour,
    tgt_hist, tgt_app, det_colours)` takes tick k's features (NaN rows when absent; tgt_app NaN between the 5 Hz
    samples) and returns the layer 1 signals at k."""

    def __init__(self, ticks, family, colour_rule, dt=DT):
        self.n, self.family, self.rule, self.dt = ticks, family, colour_rule, dt
        self.lock = None
        self.g1 = np.full(ticks, np.nan)
        self.app, self.hist = [], []
        self.proto_app = self.proto_hist = None
        self.last, self.age = np.nan, HOLD_TICKS + 1
        self.out = {k: np.full(ticks, np.nan) for k in LAYER1}

    def set_lock(self, k):
        self.lock = k

    def step(self, k, tgt_colour, tgt_hist, tgt_app, det_colours):
        vals = {name: np.nan for name in LAYER1}
        if self.lock is None or self.family is None or k < self.lock:
            return vals
        lock = self.lock
        proto_end = lock + int(round(PROTO_S / self.dt))
        f = _features(tgt_colour)
        if f is not None:
            self.g1[k] = cc.mismatch(f, self.family, self.rule)
        w = int(round(G1_SMOOTH_S / self.dt))
        seg = self.g1[max(lock, k - w + 1):k + 1]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            vals["g1_colour"] = float(np.median(seg))
        app = np.asarray(tgt_app, np.float64)
        hist = np.asarray(tgt_hist, np.float64)
        if k < proto_end:
            if app.size and np.isfinite(app).all():
                self.app.append(app)
            if np.isfinite(hist).all():
                self.hist.append(hist)
        else:
            if k == proto_end:
                if len(self.app) >= 3:
                    p = np.mean(self.app, 0)
                    self.proto_app = p / np.linalg.norm(p)
                if len(self.hist) >= 3:
                    self.proto_hist = np.mean(self.hist, 0)
            if self.proto_app is not None:
                if app.size and np.isfinite(app).all():
                    self.last, self.age = 1.0 - float(app @ self.proto_app / max(np.linalg.norm(app), 1e-9)), 0
                    vals["g3_app"] = self.last
                else:
                    self.age += 1
                    if self.age <= HOLD_TICKS:
                        vals["g3_app"] = self.last
            if self.proto_hist is not None and np.isfinite(hist).all():
                vals["g3_hist"] = float(np.sqrt(max(0.0, 1.0 - np.sqrt(hist * self.proto_hist).sum())))
        vals["g4_matches"] = float(sum(cc.family(_features(c), self.rule) == self.family
                                       for c in det_colours if _features(c) is not None))
        for name, v in vals.items():
            self.out[name][k] = v
        return vals


class MonitorStream:
    """The frozen monitor in flight (record only): layers 2 and 3 (signals_stream.Stream), layer 1 (Layer1Stream), the
    rank scores, the layer and monitor scores, and the alarm (score >= tau for k ticks; the pick check at the lock)."""

    def __init__(self, rule, ticks, family, dt=DT):
        from .signals_stream import Stream
        self.rule = rule
        self.chosen, self.k, self.tau = rule["chosen"], int(rule["k"]), float(rule["dev_tau"])
        self.ranks = {n: Rank(quantiles=q) for n, q in rule["ranks"].items()}
        self.s23 = Stream(ticks, dt)
        self.s1 = Layer1Stream(ticks, family, rule["colour_rule"], dt)
        self.score = np.zeros(ticks)
        self.alarm = np.zeros(ticks, bool)
        self.layer = {name: np.zeros(ticks) for name in LAYERS + ("geometry",)}
        self.run = 0
        self.pick_u = None
        self.lock = None

    def set_lock(self, k, pick_raw=None):
        self.lock = k
        self.s23.set_lock(k)
        self.s1.set_lock(k)
        if pick_raw is not None:
            self.pick_u = pick_score(pick_raw, self.ranks, [c for c in self.chosen if c in PICK],
                                     self.rule.get("pick_map"))

    def step(self, k, row, tgt_colour, tgt_hist, tgt_app, det_colours):
        sig = dict(self.s23.step(k, row))
        sig.update(self.s1.step(k, tgt_colour, tgt_hist, tgt_app, det_colours))
        total = 0.0
        for name in self.chosen:
            if name in sig:
                u = float(self.ranks[name](np.array([sig[name]]))[0])
                layer = ALL_SIGNALS[name][0]
                self.layer[layer][k] = max(self.layer[layer][k], u)
                total = max(total, u)
        self.score[k] = total
        self.run = self.run + 1 if total >= self.tau else 0
        self.alarm[k] = self.run >= self.k or (k == self.lock and self.pick_u is not None and self.pick_u >= self.tau)
        return self.alarm[k]


def pick_signals(pick, picked_g1, g2):
    """The pick check's raw signals (higher is worse)."""
    from .signals import pick_signals as s3
    return {"pick_g1": picked_g1, "pick_g2_zero": float(g2 == 0), **s3(pick)}


def rank_levels():
    """The levels the quantiles are kept at: 0..0.999 evenly, then the upper tail on a log scale down to 1e-7 (a flight
    has ~1,000 normal ticks, so a 10% per-flight false-alarm rate sits near the 1e-4 tail of the tick distribution)."""
    return np.unique(np.r_[np.linspace(0.0, 0.999, 1000), 1.0 - np.logspace(-3, -7, 400), 1.0])


class Rank:
    """u = share of the normal values below x (fitted once, kept as quantiles so the rule file stays small):
    the largest kept level whose quantile is below x; 0 for NaN."""

    def __init__(self, values=None, quantiles=None):
        self.g = rank_levels()
        if quantiles is None:
            v = np.asarray(values, float)
            v = v[np.isfinite(v)]
            quantiles = np.quantile(v, self.g, method="inverted_cdf").tolist() if len(v) else []
        self.q = np.asarray(quantiles, float)

    def __call__(self, x):
        x = np.asarray(x, float)
        if not len(self.q):
            return np.zeros_like(x)
        i = np.searchsorted(self.q, np.where(np.isfinite(x), x, -np.inf), side="left")
        u = np.where(i > 0, self.g[np.maximum(i - 1, 0)], 0.0)
        u = np.where(i >= len(self.q), 1.0, u)
        return np.where(np.isfinite(x), u, 0.0)


def layer_scores(sig, ranks, chosen):
    """{layer: per-tick score} and the monitor score: the max of the chosen signals' u per layer, then over layers."""
    n = len(next(iter(sig.values())))
    layers = {}
    for name in chosen:
        layer = ALL_SIGNALS[name][0]
        u = ranks[name](sig[name])
        layers[layer] = np.maximum(layers.get(layer, np.zeros(n)), u)
    total = np.zeros(n)
    for v in layers.values():
        total = np.maximum(total, v)
    return layers, total


def map_pick(u, pick_map):
    """Put the pick check's rank u (a share of the right picks) on the flight scale: the u-quantile of the normal
    flights' maximum tick score (`pick_map`, sorted). A pick check that fires on x% of right picks then costs x% of
    the flights, as the normal stretch does; without the map a single pick's u can hardly reach a tau set on the
    maximum of ~1,000 ticks."""
    if pick_map is None or not len(pick_map):
        return u
    return float(np.quantile(np.asarray(pick_map, float), min(max(u, 0.0), 1.0), method="inverted_cdf"))


def pick_score(raw, ranks, chosen, pick_map=None):
    """The pick check's score: the max of the chosen pick signals' u (G2 = 0 counts as 1), on the flight scale."""
    if not chosen:
        return 0.0
    u = 0.0
    for name in chosen:
        if name == "pick_g2_zero":
            u = max(u, float(raw[name]))
        elif name in raw and np.isfinite(raw[name]):
            u = max(u, float(ranks[name](raw[name])))
    return map_pick(u, pick_map)


def alarm(score, tau, k, lock_tick=None, pick_u=None):
    """Bool per tick: score >= tau for k ticks in a row; the pick check fires at the lock tick on its own."""
    above = np.asarray(score) >= tau
    run = np.zeros(len(above), int)
    count = 0
    for i, a in enumerate(above):
        count = count + 1 if a else 0
        run[i] = count
    out = run >= k
    if lock_tick is not None and pick_u is not None and pick_u >= tau and lock_tick < len(out):
        out[lock_tick] = True
    return out


TYPE_GROUP = {"first_pick": "first_pick", "loss": "loss", "loss_view": "loss", "silent": "silent",
              "identity_unknown": "silent"}
CROSS_SIGNALS = ("cross_risk", "tracks_in_gate")
K1_SIGNALS = ("unmatched_s", "unmatched_ratio")


def declare(k, layers, u, tau, lock_tick, pick_u, box_present, g4=None):
    """The failure type declared by an alarm at tick k (monitor_plan table 7). `layers`: per-tick layer scores;
    `u`: per-tick rank u of the chosen signals; `g4`: per-tick count of on-screen boxes of the sentence's colour.

        first_pick        the pick check fired at the lock tick
        loss_view         no tracking box, or K1 (no detection joined to the track) over tau, and the geometry layer
                          (K7, K8: the target leaving the view) over tau
        loss              no tracking box or K1 over tau otherwise (occlusion)
        identity_unknown  a crossing signal (K6) over tau and another box of the sentence's colour on screen
        silent            the grounding or kinematic layer over tau
        loss              only the self layer over tau (the detections are fading)"""
    zero = np.zeros(k + 1)
    if lock_tick is not None and k == lock_tick and pick_u is not None and pick_u >= tau:
        return "first_pick"
    k1 = any(u[n][k] >= tau for n in K1_SIGNALS if n in u)
    if not box_present[k] or k1:
        return "loss_view" if layers.get("geometry", zero)[k] >= tau else "loss"
    crossing = any(u[n][k] >= tau for n in CROSS_SIGNALS if n in u)
    if crossing and g4 is not None and np.isfinite(g4[k]) and g4[k] >= 2:
        return "identity_unknown"
    if layers.get("grounding", zero)[k] >= tau or layers.get("kinematic", zero)[k] >= tau:
        return "silent"
    return "loss" if layers.get("self", zero)[k] >= tau else "silent"
