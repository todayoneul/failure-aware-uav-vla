"""Layer 1 colour match (docs/monitor_plan.md 4.2, G1 and G2): the colour family of the car inside a box, from the
RGB frame alone, against the sentence's colour family. Pure numpy; no model.

Car pixels. The central `centre_frac` of the box (by width and height). A detector box seen from 15 m above is mostly
the car's roof, bonnet and windows; the road shows at its edges. (Keeping only the pixels unlike the box's edge band
was tried first on the fit scenes and lost gray and silver cars, which look like the road: docs/failure_map.md 4.)
With an instance mask (ground truth, used only to measure the upper bound) the mask's pixels are used instead.

Features of those pixels (CIE Lab, D65):
    light     a percentile of L* (`light_pct`)
    chroma    the 75th percentile of C*
    hue       the HSV hue of the median RGB of the chromatic pixels (C* >= CHROMATIC_PIXEL), named with the hue table
              of the trial sentences (trials.HUES), so a box's family and the sentence's family use the same names

Rule (thresholds fitted on the saved demo-1 training scenes, scripts/colour_dev.py):
    chromatic  if chroma >= chroma_min: the hue's family
    otherwise  black if light < light_black, white if light >= light_white, else gray
`family_probs` turns this into probabilities with logistic ramps of width SOFT_C and SOFT_L around the thresholds, so
G1 = 1 - p(sentence's family) is a continuous score (higher is worse) for the monitor's rank fusion.

Nearest-centroid classifier (decision 2 of docs/monitor_plan.md 9: used when the rule's box-only accuracy on the check
scenes is under 90%). A rule dict holding "centroids" (family -> mean of `vector`) and "scale" (per-feature standard
deviation over the fit cars) classifies by the standardized distance instead, with p proportional to exp(-d^2 / 2).
`vector` is [L* 25th, 50th, 75th percentile, C* 50th, 75th percentile, median a*, median b*] of the car pixels.
"""
import numpy as np

FAMILIES = ("white", "gray", "black", "red", "orange", "yellow", "green", "blue", "purple")
ACHROMATIC = ("white", "gray", "black")
HUES = (("red", -20.0, 15.0), ("orange", 15.0, 40.0), ("yellow", 40.0, 70.0), ("green", 70.0, 170.0),
        ("blue", 170.0, 260.0), ("purple", 260.0, 340.0))   # trials.HUES (trials.py needs the simulator's module)
CHROMATIC_PIXEL = 15.0
MIN_PIXELS = 30
SOFT_C, SOFT_L = 3.0, 3.0

DEFAULT_RULE = {"centre_frac": 0.9, "light_pct": 50, "chroma_min": 6.0, "light_black": 55.0, "light_white": 56.0}


def srgb_to_lab(rgb):
    """CIE Lab (D65) of uint8 sRGB values (..., 3)."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def hsv_hue(rgb):
    r, g, b = (float(x) / 255.0 for x in rgb)
    mx, mn = max(r, g, b), min(r, g, b)
    if mx == mn:
        return 0.0
    d = mx - mn
    if mx == r:
        h = ((g - b) / d) % 6
    elif mx == g:
        h = (b - r) / d + 2
    else:
        h = (r - g) / d + 4
    return 60.0 * h


def hue_family(h):
    h = h - 360.0 if h >= 340.0 else h
    for name, low, high in HUES:
        if low <= h < high:
            return name
    raise ValueError(h)


def car_pixels(img, box, centre_frac):
    """(rgb (N, 3), lab (N, 3)) of the central `centre_frac` of `box`, or None if too few pixels."""
    hgt, wid = img.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in box)
    mx, my = (x1 - x0) * (1 - centre_frac) / 2, (y1 - y0) * (1 - centre_frac) / 2
    xa, ya = max(0, int(round(x0 + mx))), max(0, int(round(y0 + my)))
    xb, yb = min(wid, int(round(x1 - mx))), min(hgt, int(round(y1 - my)))
    if xb <= xa or yb <= ya:
        return None
    rgb = img[ya:yb, xa:xb].reshape(-1, 3)
    if len(rgb) < MIN_PIXELS:
        return None
    return rgb, srgb_to_lab(rgb)


def features(rgb, lab, light_pct):
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    chromatic = chroma >= CHROMATIC_PIXEL
    hue = hsv_hue(np.median(rgb[chromatic], axis=0)) if chromatic.sum() >= MIN_PIXELS // 2 else None
    light = np.percentile(lab[:, 0], [25, 50, 75])
    vec = [*light, *np.percentile(chroma, [50, 75]), float(np.median(lab[:, 1])), float(np.median(lab[:, 2]))]
    return {"light": float(np.percentile(lab[:, 0], light_pct)), "chroma": float(np.percentile(chroma, 75)),
            "hue": hue, "pixels": int(len(lab)), "vector": [float(v) for v in vec]}


def box_features(img, box, rule=DEFAULT_RULE):
    px = car_pixels(img, box, rule["centre_frac"])
    return None if px is None else features(*px, rule["light_pct"])


def mask_features(img, mask, rule=DEFAULT_RULE):
    if mask.sum() < MIN_PIXELS:
        return None
    rgb = img[mask]
    return features(rgb, srgb_to_lab(rgb), rule["light_pct"])


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def family_probs(f, rule=DEFAULT_RULE):
    """{family: probability} of the features `f` (None: uniform, the colour cannot be told)."""
    if f is None:
        return {k: 1.0 / len(FAMILIES) for k in FAMILIES}
    if "centroids" in rule:
        return centroid_probs(f["vector"], rule)
    p = dict.fromkeys(FAMILIES, 0.0)
    chromatic = _sig((f["chroma"] - rule["chroma_min"]) / SOFT_C) if f["hue"] is not None else 0.0
    if chromatic > 0:
        p[hue_family(f["hue"])] += chromatic
    black = _sig((rule["light_black"] - f["light"]) / SOFT_L)
    white = _sig((f["light"] - rule["light_white"]) / SOFT_L)
    rest = 1.0 - chromatic
    p["black"] += rest * black
    p["white"] += rest * (1 - black) * white
    p["gray"] += rest * (1 - black) * (1 - white)
    return p


def centroid_probs(vector, rule):
    names = list(rule["centroids"])
    c = np.array([rule["centroids"][k] for k in names])
    d2 = (((np.asarray(vector) - c) / np.asarray(rule["scale"])) ** 2).sum(1)
    w = np.exp(-(d2 - d2.min()) / 2.0)
    p = dict.fromkeys(FAMILIES, 0.0)
    for k, v in zip(names, w / w.sum()):
        p[k] = float(v)
    return p


def fit_centroids(vectors, families, rule):
    """A copy of `rule` with the nearest-centroid classifier fitted on `vectors` (one per car) and their families."""
    x = np.asarray(vectors, float)
    fam = np.asarray(families)
    scale = x.std(0)
    scale[scale == 0] = 1.0
    cents = {k: x[fam == k].mean(0).tolist() for k in FAMILIES if (fam == k).any()}
    return dict(rule, centroids=cents, scale=scale.tolist())


def sentence_family(text):
    """The colour family named in an English trial sentence (its first family word), or None. The trial sentences
    name the family word itself; a real sentence needs a colour-name extractor first (docs/monitor_plan.md 8)."""
    found = [w for w in text.lower().replace(",", " ").split() if w in FAMILIES]
    return found[0] if found else None


def family(f, rule=DEFAULT_RULE):
    p = family_probs(f, rule)
    return max(p, key=p.get) if f is not None else None


def mismatch(f, sentence_family, rule=DEFAULT_RULE):
    """G1: 1 - p(the sentence's colour family). Higher is worse."""
    return 1.0 - family_probs(f, rule)[sentence_family]
