"""Stage 4, step 6 (docs/monitor_plan.md 3.3): after a silent switch, can the followed car be told apart from the
target by its look? Analysis only: it uses the re-measured ground-truth owner of the tracking box
(scripts/render_evidence.py full), which the monitor never sees. No simulator.

For each fit flight, the prototype is the monitor's (src/car_follow/monitor.py: mean over the first PROTO_S after the
lock). Distances per drawn tick, not held:
    app   1 - cosine of the DINOv2 box features to the prototype (5 Hz)
    hist  Hellinger distance of the Lab histogram to the prototype
Reference ("jitter"): the same distances on the normal ticks of every fit flight while the box is on the target.
Per silent failure: the distances on the ticks after t_fail while the box is on another car, by distractor level
(twin, near_twin, other), as the median and as the share of ticks above the reference's 95th and 99th percentiles.

Run from the car_follow folder:
    uv run python scripts/h2_appearance.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.failure_labels import flights  # noqa: E402
from scripts.flight_signals import refuse_sealed  # noqa: E402
from src.car_follow import failure_metrics as fm  # noqa: E402
from src.car_follow.monitor import PROTO_S  # noqa: E402
from src.car_follow.signals import DT  # noqa: E402

EVAL = ROOT / "outputs" / "demo1_eval"
LABELS = ROOT / "outputs" / "failure_labels"
OUT = ROOT / "outputs" / "failure_map"
FIT_RUNS = ("config3_fdev", "config3_fdevx")
LEVELS = ("twin", "near_twin", "other")
TARGET = 0


def distances(z, lock, n):
    app, hist = z["tgt_app"].astype(np.float64), z["tgt_hist"].astype(np.float64)
    end = lock + int(round(PROTO_S / DT))
    d_app, d_hist = np.full(n, np.nan), np.full(n, np.nan)
    sel = [k for k in range(lock, min(end, n)) if app.shape[1] and np.isfinite(app[k]).all()]
    if len(sel) >= 3:
        p = app[sel].mean(0)
        p /= np.linalg.norm(p)
        for k in range(end, n):
            if np.isfinite(app[k]).all():
                d_app[k] = 1.0 - float(app[k] @ p / max(np.linalg.norm(app[k]), 1e-9))
    sel = [k for k in range(lock, min(end, n)) if np.isfinite(hist[k]).all()]
    if len(sel) >= 3:
        p = hist[sel].mean(0)
        for k in range(end, n):
            if np.isfinite(hist[k]).all():
                d_hist[k] = float(np.sqrt(max(0.0, 1.0 - np.sqrt(hist[k] * p).sum())))
    return {"app": d_app, "hist": d_hist}


def main():
    ref = {"app": [], "hist": []}
    silent = []
    for run in FIT_RUNS:
        result = json.loads((EVAL / f"{run}.json").read_text(encoding="utf-8"))
        refuse_sealed(run, result)
        labs = {(f["trial"], f["language"]): f
                for f in json.loads((LABELS / f"{run}.json").read_text(encoding="utf-8"))["flights"]}
        for tid, lang, _ in flights(result):
            lab = labs[(tid, lang)]
            if lab["lock_tick"] is None:
                continue
            z = np.load(OUT / "render" / run / "full" / f"{tid}_{lang}.npz")
            n = lab["ticks"]
            d = distances(z, lab["lock_tick"], n)
            own = z["gt_tgt_owner"]
            normal = fm.normal_mask(lab) & (own == TARGET)
            for m in ref:
                ref[m].append(d[m][normal & np.isfinite(d[m])])
            if lab["failure"] and fm.group_of(lab["failure"]) == "silent":
                t = lab["t_fail_tick"]
                after = (np.arange(n) >= t) & (own >= 0) & (own != TARGET)
                before = (np.arange(n) < t) & (own == TARGET)
                silent.append({"run": run, "trial": tid, "lang": lang, "failure": lab["failure"],
                               "level": lab["conditions"]["distractor"], "d": d, "after": after, "before": before})
    ref = {m: np.concatenate(v) for m, v in ref.items()}
    pct = {m: {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)),
               "p99": float(np.percentile(v, 99)), "ticks": int(len(v))} for m, v in ref.items()}
    print("reference (normal ticks, box on the target, fit flights): " +
          "; ".join(f"{m} median {p['p50']:.3f}, p95 {p['p95']:.3f}, p99 {p['p99']:.3f} ({p['ticks']} ticks)"
                    for m, p in pct.items()))
    rows, by_level = [], {}
    for s in silent:
        row = {k: s[k] for k in ("run", "trial", "lang", "failure", "level")}
        for m in ("app", "hist"):
            a = s["d"][m][s["after"] & np.isfinite(s["d"][m])]
            b = s["d"][m][s["before"] & np.isfinite(s["d"][m])]
            row[m] = {"after_ticks": int(len(a)),
                      "after_median": round(float(np.median(a)), 4) if len(a) else None,
                      "before_median": round(float(np.median(b)), 4) if len(b) else None,
                      "after_above_p95": round(float(np.mean(a > pct[m]["p95"])), 3) if len(a) else None,
                      "after_above_p99": round(float(np.mean(a > pct[m]["p99"])), 3) if len(a) else None}
        rows.append(row)
        by_level.setdefault(row["level"], []).append(row)
    summary = {}
    print("silent failures, box on another car after t_fail:")
    for lvl in LEVELS:
        sel = by_level.get(lvl, [])
        summary[lvl] = {"flights": len(sel)}
        for m in ("app", "hist"):
            have = [r[m] for r in sel if r[m]["after_median"] is not None]
            summary[lvl][m] = {
                "flights_with_after_ticks": len(have),
                "median_of_after_medians": round(float(np.median([h["after_median"] for h in have])), 4) if have else None,
                "median_share_above_p95": round(float(np.median([h["after_above_p95"] for h in have])), 3) if have else None,
                "flights_mostly_above_p95": sum(h["after_above_p95"] >= 0.5 for h in have)}
        a, h = summary[lvl]["app"], summary[lvl]["hist"]
        print(f"  {lvl:9} {len(sel):2} flights: app after-median {a['median_of_after_medians']} "
              f"(share > p95 {a['median_share_above_p95']}, mostly above {a['flights_mostly_above_p95']}/"
              f"{a['flights_with_after_ticks']}); hist after-median {h['median_of_after_medians']} "
              f"(share > p95 {h['median_share_above_p95']}, mostly above {h['flights_mostly_above_p95']}/"
              f"{h['flights_with_after_ticks']})")
    for r in rows:
        print(f"    {r['trial']}_{r['lang']} {r['level']:9} {r['failure']:16} app {r['app']['before_median']} -> "
              f"{r['app']['after_median']} ({r['app']['after_ticks']} ticks, > p95 {r['app']['after_above_p95']}); "
              f"hist {r['hist']['before_median']} -> {r['hist']['after_median']} (> p95 {r['hist']['after_above_p95']})")
    out = OUT / "h2_appearance.json"
    out.write_text(json.dumps({"reference": pct, "by_level": summary, "flights": rows}, indent=1), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
