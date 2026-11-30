"""Stage 4, steps 6 and 7 (docs/monitor_plan.md 3.4, 4.5, 5 and 7): the three-layer monitor on flight records of open
runs. No simulator. Sealed runs are refused (scripts/flight_signals.refuse_sealed), with no option to open them.

    layers  the failure map's table (research_plan table 5) on the fit flights: each layer alone, and each signal
            alone, at its dev threshold (10% per-flight false alarm on the fit flights): detection per failure group,
            the median alarm time against t_fail
    fit     choose the signals of each layer and k on the fit flights (greedy forward selection; objective: the mean
            detection rate of the silent, loss and first-pick groups at the dev threshold), fit the rank scores on
            the normal ticks and the right picks, and freeze it all to outputs/failure_map/monitor_rule.json with the
            code hashes. Written once.
    check   run the frozen monitor once on the check runs at the frozen dev threshold: per-flight false alarm,
            detection per group, declared types. Each later run of 'check' is counted in the rule file's log.

Inputs per flight: outputs/failure_map/signals/<run>/ (layers 2, 3; scripts/flight_signals.py),
outputs/failure_map/render/<run>/full/ (layer 1 features; scripts/render_evidence.py full) and the pick check rows
(scripts/pick_check.py). A flight without layer 1 features gets NaN layer 1 signals and is counted.

Run from the car_follow folder:
    uv run python scripts/monitor_offline.py layers
    uv run python scripts/monitor_offline.py fit
    uv run python scripts/monitor_offline.py check
    uv run python scripts/monitor_offline.py stream   # layers 2, 3 tick by tick = on the record, every open flight
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.failure_labels import flights, sources  # noqa: E402
from scripts.flight_signals import refuse_sealed  # noqa: E402
from scripts.pick_check import sentence_family  # noqa: E402
from src.car_follow import failure_metrics as fm, monitor as mon  # noqa: E402
from src.car_follow.signals import DT  # noqa: E402

EVAL = ROOT / "outputs" / "demo1_eval"
LABELS = ROOT / "outputs" / "failure_labels"
OUT = ROOT / "outputs" / "failure_map"
FIT_RUNS = ("config3_fdev", "config3_fdevx")
CHECK_RUNS = ("config3_a2_tight_rate", "config3_tight_queue", "config3_final_confirm_rates_nvidia",
              "config3_step4_label_check", "config3_cut_behind", "config3_a4_dev2_guard-on_rfdetr-small_qlora1",
              "config3_faux")
K_GRID = (1, 5, 10, 20)
DEV_FA = 0.10
GROUPS = ("silent", "loss", "first_pick")
RULE = OUT / "monitor_rule.json"
CODE = ("src/car_follow/monitor.py", "src/car_follow/signals.py", "src/car_follow/colour_check.py",
        "src/car_follow/failure_metrics.py", "scripts/monitor_offline.py", "scripts/render_evidence.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(runs, colour_rule, pick_rows):
    rows = []
    for run in runs:
        result = json.loads((EVAL / f"{run}.json").read_text(encoding="utf-8"))
        refuse_sealed(run, result)
        by_id, _ = sources(result)
        labs = {(f["trial"], f["language"]): f
                for f in json.loads((LABELS / f"{run}.json").read_text(encoding="utf-8"))["flights"]}
        for tid, lang, row in flights(result):
            stem = f"{tid}_{lang}"
            lab = labs[(tid, lang)]
            z = np.load(OUT / "signals" / run / f"{stem}.npz")
            sig = {k: z[k].astype(float) for k in mon.SIGNALS}
            n = lab["ticks"]
            lock = lab["lock_tick"]
            fam = sentence_family(by_id[tid]["sentence"]["en"])
            rpath = OUT / "render" / run / "full" / f"{stem}.npz"
            if rpath.exists():
                render = dict(np.load(rpath))
                ev = np.load(EVAL / run / f"{stem}.npz")
                sig.update(mon.layer1_signals(render, ev["det_tick"], fam, colour_rule, lock, n))
                box_present = np.isfinite(ev["box"]).all(1)
            else:
                sig.update({k: np.full(n, np.nan) for k in mon.LAYER1})
                ev = np.load(EVAL / run / f"{stem}.npz")
                box_present = np.isfinite(ev["box"]).all(1)
            pr = pick_rows.get((run, tid, lang))
            pick = row.get("pick")
            raw = mon.pick_signals(pick, pr["g1"] if pr and pr["faithful"] else np.nan,
                                   pr["g2"] if pr and pr["faithful"] else -1) if pick else None
            rows.append({"run": run, "trial": tid, "lang": lang, "labels": lab, "sig": sig, "pick_raw": raw,
                         "box_present": box_present, "has_render": rpath.exists(),
                         "right_pick": bool(pick and pick["right"] and pick.get("track_started", True)),
                         "group": fm.group_of(lab["failure"]) if lab["failure"] else None})
    return rows


def fit_ranks(rows):
    ranks = {}
    for name in mon.ALL_SIGNALS:
        vals = [r["sig"][name][fm.normal_mask(r["labels"])] for r in rows if r["labels"]["lock_tick"] is not None]
        ranks[name] = mon.Rank(np.concatenate(vals) if vals else [])
    for name in ("pick_g1", "vlm_low_conf"):
        vals = [r["pick_raw"][name] for r in rows if r["pick_raw"] and r["right_pick"]]
        vals = [v for v in vals if np.isfinite(v)]
        ranks[name] = mon.Rank(vals)
    return ranks


def running_min(x, k):
    if k <= 1:
        return x
    from numpy.lib.stride_tricks import sliding_window_view
    out = np.full(len(x), -np.inf)
    if len(x) >= k:
        out[k - 1:] = sliding_window_view(x, k).min(1)
    return out


class Prepared:
    """Per flight: the u of every signal (computed once), the pick u, the normal mask and the detection window."""

    def __init__(self, rows, ranks):
        self.items = []
        for r in rows:
            lab = r["labels"]
            u = {name: ranks[name](r["sig"][name]) for name in mon.ALL_SIGNALS}
            pu = {}
            if r["pick_raw"]:
                for name in ("pick_g1", "vlm_low_conf"):
                    v = r["pick_raw"][name]
                    pu[name] = float(ranks[name](v)) if np.isfinite(v) else 0.0
                pu["pick_g2_zero"] = float(r["pick_raw"]["pick_g2_zero"])
            win = None
            if lab["t_fail_tick"] is not None:
                t = lab["t_fail_tick"]
                lo = max(0, t - fm._ticks(fm.L_S))
                if lab["lock_tick"] is not None and lab["failure"] != "first_pick":
                    lo = max(lo, lab["lock_tick"])
                hi = lab["ticks"] if lab["recovered_tick"] is None else lab["recovered_tick"]
                win = (lo, hi)
            self.items.append({"u": u, "pu": pu, "normal": fm.normal_mask(lab), "win": win, "row": r,
                               "lock": lab["lock_tick"]})

    def scores(self, chosen, k, pick_map=None):
        """Per flight: (running-min score per tick, pick score at the lock or None). The pick score is the pick
        signals' u put on the flight scale (monitor.map_pick) with `pick_map`, or with these flights' own normal
        maxima when none is given (fit); the map used is kept in self.pick_map."""
        rms, raw = [], []
        for it in self.items:
            n = len(it["normal"])
            s = np.zeros(n)
            for name in chosen:
                if name in it["u"]:
                    s = np.maximum(s, it["u"][name])
            picks = [it["pu"][p] for p in chosen if p in it["pu"]]
            rms.append(running_min(s, k))
            raw.append(max(picks) if picks else None)
        if pick_map is None:
            pick_map = sorted(float(rm[it["normal"]].max()) for it, rm in zip(self.items, rms)
                              if it["lock"] is not None and it["normal"].any())
        self.pick_map = pick_map
        return [(rm, None if p is None else mon.map_pick(p, pick_map)) for rm, p in zip(rms, raw)]

    def flight_score(self, it, rm, pu):
        m = it["normal"]
        v = float(rm[m].max()) if m.any() else -math.inf
        lock = it["lock"]
        if pu is not None and lock is not None and lock < len(m) and m[lock]:   # the pick check is in the stretch
            v = max(v, pu)
        return v

    def dev_tau(self, sc, share=DEV_FA):
        fs = [self.flight_score(it, rm, pu) for it, (rm, pu) in zip(self.items, sc) if it["lock"] is not None]
        vals = sorted({v for v in fs if v > -math.inf})
        for tau in [-math.inf] + [math.nextafter(v, math.inf) for v in vals]:
            fa = np.mean([v >= tau for v in fs])
            if fa <= share:
                return tau, float(fa)
        return math.inf, 0.0

    def detect(self, it, rm, pu, tau, cap_s=None):
        """(detected, first alarm tick or None) in the detection window (ending `cap_s` after t_fail if given)."""
        lo, hi = it["win"]
        if cap_s is not None:
            hi = min(hi, it["row"]["labels"]["t_fail_tick"] + fm._ticks(cap_s) + 1)
        ticks = []
        hits = np.flatnonzero(rm[lo:hi] >= tau)
        if len(hits):
            ticks.append(lo + int(hits[0]))
        if pu is not None and pu >= tau and it["lock"] is not None and lo <= it["lock"] < hi:
            ticks.append(it["lock"])
        return (bool(ticks), min(ticks) if ticks else None)

    def declared(self, it, chosen, tau, pu, tick):
        """The type the monitor declares at `tick` (src/car_follow/monitor.declare, table 7)."""
        n = len(it["normal"])
        layers = {}
        for name in chosen:
            if name in it["u"]:
                layer = mon.ALL_SIGNALS[name][0]
                layers[layer] = np.maximum(layers.get(layer, np.zeros(n)), it["u"][name])
        u = {name: it["u"][name] for name in chosen if name in it["u"]}
        return mon.declare(tick, layers, u, tau, it["lock"], pu, it["row"]["box_present"],
                           it["row"]["sig"].get("g4_matches"))

    def evaluate(self, chosen, k, tau=None, types=False, pick_map=None):
        sc = self.scores(chosen, k, pick_map)
        if tau is None:
            tau, fa = self.dev_tau(sc)
        fa_flights = [self.flight_score(it, rm, pu) >= tau for it, (rm, pu) in zip(self.items, sc)
                      if it["lock"] is not None]
        res = {"tau": tau, "k": k, "false_alarm": fm._rate(sum(fa_flights), len(fa_flights)), "groups": {}}
        for g in GROUPS:
            det, delays, decl = 0, [], {}
            members = [(it, s) for it, s in zip(self.items, sc) if it["row"]["group"] == g]
            for it, (rm, pu) in members:
                d, a = self.detect(it, rm, pu, tau)
                det += d
                if a is not None:
                    delays.append((a - it["row"]["labels"]["t_fail_tick"]) * DT)
                    if types:
                        t = self.declared(it, chosen, tau, pu, a)
                        decl[t] = decl.get(t, 0) + 1
            caps = {f"within_{c:g}s": fm._rate(sum(self.detect(it, rm, pu, tau, c)[0] for it, (rm, pu) in members),
                                               len(members)) for c in (2.0, 5.0)}
            res["groups"][g] = {"rate": fm._rate(det, len(members)), **caps,
                                "delay_s_median": round(float(np.median(delays)), 2) if delays else None}
            if g == "first_pick":
                res["groups"][g]["pick_check"] = fm._rate(sum(pu is not None and pu >= tau for _, (_, pu) in members),
                                                          len(members))
            if types:
                right = sum(v for t, v in decl.items() if mon.TYPE_GROUP[t] == g)
                res["groups"][g]["declared"] = dict(sorted(decl.items()))
                res["groups"][g]["type_accuracy"] = fm._rate(right, sum(decl.values()))
        return res


def objective(res):
    """Mean over the failure groups of the detection rate within 5 s of t_fail (a later alarm is not counted: the
    first-pick window otherwise runs to the flight's end). The first-pick group counts only the pick check at the
    lock (table 7): every trial starts the drone over the true target, so a wrong pick is off-centre by the trial
    layout and the geometry layer (K8) would catch it for a reason an arbitrary start does not have
    (docs/failure_map.md 10.1)."""
    rates = [res["groups"][g]["within_5s"]["rate"] or 0.0 for g in GROUPS if g != "first_pick"]
    rates.append(res["groups"]["first_pick"]["pick_check"]["rate"] or 0.0)
    return float(np.mean(rates))


def candidates(rows):
    names = list(mon.SIGNALS) + list(mon.LAYER1) + list(mon.PICK)
    if not any(r["has_render"] for r in rows):
        names = [n for n in names if n not in mon.LAYER1]
    return names


def cmd_layers(prep, rows):
    table = {"layers": {}, "signals": {}}
    by_layer = {}
    for name in candidates(rows):
        layer = (mon.ALL_SIGNALS.get(name) or mon.PICK[name])[0]
        by_layer.setdefault(layer, []).append(name)
        table["signals"][name] = prep.evaluate([name], 1)
    for layer, names in by_layer.items():
        table["layers"][layer] = prep.evaluate(names, 1)
    print("each layer alone (all its signals, k = 1) at its dev threshold on the fit flights:")
    for layer, res in table["layers"].items():
        print(f"  {layer:10} tau {res['tau']:.4f} FA {res['false_alarm']['rate']}: " + ", ".join(
            f"{g} {res['groups'][g]['rate']['k']}/{res['groups'][g]['rate']['n']} "
            f"(5 s {res['groups'][g]['within_5s']['k']}, delay {res['groups'][g]['delay_s_median']})"
            for g in GROUPS))
    print("each signal alone:")
    for name, res in table["signals"].items():
        print(f"  {name:16} FA {res['false_alarm']['rate']}: " + ", ".join(
            f"{g} {res['groups'][g]['rate']['k']}/{res['groups'][g]['rate']['n']} "
            f"(5 s {res['groups'][g]['within_5s']['k']})" for g in GROUPS))
    (OUT / "layers.json").write_text(json.dumps(table, indent=1, default=float), encoding="utf-8")


def cmd_fit(prep, rows, ranks, colour_rule):
    if RULE.exists():
        raise SystemExit(f"{RULE.relative_to(ROOT)} exists: the monitor is frozen once")
    first = OUT / "monitor_rule_first_fit_not_adopted.json"
    note = ("refit before any check run: the first fit (kept in " + first.name + ") caught the wrong first picks "
            "with K8 because of the trial start layout, declared losses from the box alone, and the second fit left "
            "the pick check unused (a pick's u is not on the flight scale) (docs/failure_map.md 10.1)") if first.exists() else None
    names = candidates(rows)
    best_all = None
    for k in K_GRID:
        chosen, best = [], -1.0
        while True:
            trial = [(objective(prep.evaluate(chosen + [n], k)), n) for n in names if n not in chosen]
            if not trial:
                break
            score, n = max(trial)
            if score <= best + 1e-9:
                break
            chosen.append(n)
            best = score
        res = prep.evaluate(chosen, k, types=True)
        print(f"  k {k:2}: objective {best:.4f} with {chosen}")
        if best_all is None or best > best_all[0] + 1e-9:
            best_all = (best, k, chosen, res)
    _, k, chosen, _ = best_all
    res = prep.evaluate(chosen, k, types=True)
    rule = {"chosen": chosen, "k": k, "dev_tau": res["tau"], "dev_false_alarm_share": DEV_FA,
            "pick_map": prep.pick_map,
            "fit": res, "fit_runs": list(FIT_RUNS),
            "ranks": {n: ranks[n].q.tolist() for n in chosen if n in ranks},
            "colour_rule": colour_rule, "code_sha256": {c: sha(ROOT / c) for c in CODE},
            "selection": "greedy forward over all candidates, objective mean detection within 5 s of t_fail of "
                         "silent and loss and the pick check's rate on first_pick, at the 10% dev threshold, per k "
                         "in " + str(K_GRID) + "; pick scores on the flight scale (monitor.map_pick)",
            "check_runs_log": [], "note": note}
    RULE.write_text(json.dumps(rule, indent=1, default=float), encoding="utf-8")
    print(f"frozen: k {k}, signals {chosen}, dev tau {res['tau']:.4f}; fit: FA {res['false_alarm']['rate']}, " +
          ", ".join(f"{g} {res['groups'][g]['rate']['k']}/{res['groups'][g]['rate']['n']} (5 s "
                    f"{res['groups'][g]['within_5s']['k']}, declared {res['groups'][g]['declared']})" for g in GROUPS))


def cmd_check(colour_rule, pick_rows):
    rule = json.loads(RULE.read_text(encoding="utf-8"))
    bad = [c for c in CODE if rule["code_sha256"][c] != sha(ROOT / c)]
    if bad:
        raise SystemExit(f"code changed since the monitor was frozen: {bad}")
    rows = load(CHECK_RUNS, rule["colour_rule"], pick_rows)
    ranks = {n: mon.Rank(quantiles=q) for n, q in rule["ranks"].items()}
    for n in mon.ALL_SIGNALS:
        ranks.setdefault(n, mon.Rank([]))
    for n in ("pick_g1", "vlm_low_conf"):
        ranks.setdefault(n, mon.Rank([]))
    prep = Prepared(rows, ranks)
    res = prep.evaluate(rule["chosen"], rule["k"], tau=rule["dev_tau"], types=True, pick_map=rule["pick_map"])
    per_run = {}
    for run in CHECK_RUNS:
        sub = Prepared([r for r in rows if r["run"] == run], ranks)
        per_run[run] = sub.evaluate(rule["chosen"], rule["k"], tau=rule["dev_tau"],
                                    pick_map=rule["pick_map"])["false_alarm"]
    print(f"check ({len(rows)} flights, {sum(r['has_render'] for r in rows)} with layer 1 features): FA "
          f"{res['false_alarm']} at the frozen dev tau {rule['dev_tau']:.4f}; " +
          ", ".join(f"{g} {res['groups'][g]['rate']['k']}/{res['groups'][g]['rate']['n']}" for g in GROUPS))
    for g in GROUPS:
        print(f"   {g}: within 5 s {res['groups'][g]['within_5s']['k']}, declared {res['groups'][g]['declared']}, "
              f"type accuracy {res['groups'][g]['type_accuracy']['rate']}"
              + (f", pick check {res['groups'][g]['pick_check']['k']}" if g == "first_pick" else ""))
    for run, fa in per_run.items():
        print(f"   {run}: FA {fa['k']}/{fa['n']}")
    rule["check_runs_log"].append({"flights": len(rows), "false_alarm": res["false_alarm"]})
    RULE.write_text(json.dumps(rule, indent=1, default=float), encoding="utf-8")
    (OUT / "monitor_check.json").write_text(json.dumps({"overall": res, "per_run": per_run}, indent=1,
                                                       default=float), encoding="utf-8")


def cmd_h2(rows, ranks):
    """H2 (monitor_plan 3.3) on the fit flights' silent failures: t_fail against the exposure runs (crossing, queue),
    and each signal's rank u aligned at t_fail from -10 s to +10 s (median and quartiles), drawn as small multiples."""
    silent = [r for r in rows if r["group"] == "silent"]
    near, gaps = 0, []
    for r in silent:
        lab = r["labels"]
        t = lab["t_fail_s"]
        runs = [(e["start_s"], e["start_s"] + e["length_s"]) for kind in ("crossing", "queue")
                for e in lab["exposure"][kind]]
        inside = any(a - 2.0 <= t <= b + 2.0 for a, b in runs)
        near += inside
        gaps.append(min((t - a for a, _ in runs), key=abs) if runs else None)
    print(f"H2: silent failures with t_fail within 2 s of a crossing or queue run: {near}/{len(silent)}; "
          f"t_fail - nearest run start (s): {sorted(round(g, 2) for g in gaps if g is not None)}")
    span = np.arange(-200, 201)
    shapes = {}
    for name in mon.ALL_SIGNALS:
        mat = []
        for r in silent:
            t = r["labels"]["t_fail_tick"]
            u = ranks[name](r["sig"][name])
            idx = t + span
            row = np.full(len(span), np.nan)
            ok = (idx >= max(0, r["labels"]["lock_tick"] or 0)) & (idx < len(u))
            row[ok] = u[idx[ok]]
            mat.append(row)
        mat = np.array(mat)
        if np.isfinite(mat).any():
            shapes[name] = np.nanpercentile(mat, [25, 50, 75], axis=0)
    out = {"near_exposure": [near, len(silent)], "t_fail_minus_run_start_s": gaps,
           "shapes": {k: v.round(4).tolist() for k, v in shapes.items()}, "span_s": (span * DT).tolist()}
    (OUT / "h2.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [n for n in mon.ALL_SIGNALS if n in shapes]
    cols = 4
    fig, axes = plt.subplots(int(math.ceil(len(names) / cols)), cols, figsize=(12, 2.2 * math.ceil(len(names) / cols)),
                             sharex=True, sharey=True)
    for ax, name in zip(axes.ravel(), names):
        q = shapes[name]
        ax.fill_between(span * DT, q[0], q[2], color="#9db4d6", linewidth=0)
        ax.plot(span * DT, q[1], color="#1f4e8c", linewidth=1.5)
        ax.axvline(0, color="#555555", linewidth=0.8)
        ax.set_title(f"{mon.ALL_SIGNALS[name][1]} {name}", fontsize=9)
        ax.set_ylim(0, 1.02)
        ax.grid(color="#e5e5e5", linewidth=0.5)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.supxlabel("time from t_fail (s)")
    fig.supylabel("rank u among normal ticks")
    fig.suptitle(f"Silent switch and drift, fit flights (n = {len(silent)}): median and quartiles", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "h2_shapes.png", dpi=130)
    print(f"wrote {(OUT / 'h2_shapes.png').relative_to(ROOT)}")


def cmd_stream(runs):
    """Layers 2 and 3 computed tick by tick (src/car_follow/signals_stream.py, as in flight) against the whole-record
    computation, on every flight of `runs`; and the time per tick."""
    import time
    from src.car_follow import signals, signals_stream
    bad, done, secs, ticks = [], 0, 0.0, 0
    for run in runs:
        result = json.loads((EVAL / f"{run}.json").read_text(encoding="utf-8"))
        refuse_sealed(run, result)
        for tid, lang, row in flights(result):
            ev = dict(np.load(EVAL / run / f"{tid}_{lang}.npz"))
            lock = row["pick"].get("lock_tick") if row.get("pick") else None
            full = signals.flight_signals(ev, lock)
            st = signals_stream.Stream(len(ev["track_id"]))
            t0 = time.perf_counter()
            for k, r in signals_stream.stream_rows(ev):
                if lock is not None and k == lock:
                    st.set_lock(k)
                st.step(k, r)
            secs += time.perf_counter() - t0
            ticks += len(ev["track_id"])
            for name in signals.SIGNALS:
                a, b = full[name], st.out[name]
                if not (np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])):
                    bad.append(f"{run}/{tid}_{lang}/{name}")
            done += 1
    print(f"stream vs record: {done} flights, {1000 * secs / max(ticks, 1):.3f} ms per tick streaming, "
          f"{'all identical' if not bad else str(len(bad)) + ' differences: ' + ', '.join(bad[:8])}")


def cmd_shadow(runs, baseline_runs):
    """Shadow flights (demo1_eval.py --shadow): every in-flight monitor value against the same computation on the
    saved record, tick by tick; the monitor's time per tick; ticks per second against the same trials flown without
    the monitor (`baseline_runs`)."""
    from src.car_follow import colour_check as cc, signals
    rule = json.loads(RULE.read_text(encoding="utf-8"))
    ranks = {n: mon.Rank(quantiles=q) for n, q in rule["ranks"].items()}
    bad, flights_n, ms, tps, base_tps = [], 0, [], [], []
    base = {}
    for b in baseline_runs:
        res = json.loads((EVAL / f"{b}.json").read_text(encoding="utf-8"))
        for tid, lang, row in flights(res):
            base[(tid, lang)] = row["ticks_per_s"]
    for run in runs:
        result = json.loads((EVAL / f"{run}.json").read_text(encoding="utf-8"))
        refuse_sealed(run, result)
        by_id, _ = sources(result)
        for tid, lang, row in flights(result):
            ev = dict(np.load(EVAL / run / f"{tid}_{lang}.npz"))
            n = len(ev["track_id"])
            lock = row["pick"].get("lock_tick") if row.get("pick") else None
            fam = cc.sentence_family(by_id[tid]["sentence"]["en"])
            sig = signals.flight_signals(ev, lock)
            render = {"tgt_colour": ev["sh_tgt_colour"], "tgt_hist": ev["sh_tgt_hist"], "tgt_app": ev["sh_tgt_app"],
                      "det_colour": ev["sh_det_colour"]}
            sig.update(mon.layer1_signals(render, ev["det_tick"], fam, rule["colour_rule"], lock, n))
            for name in sig:
                a, b = sig[name], ev[f"sh_sig_{name}"]
                if not (np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])):
                    bad.append(f"{tid}_{lang}/{name}")
            layers, total = mon.layer_scores(sig, ranks, [c for c in rule["chosen"] if c in mon.ALL_SIGNALS])
            pick = json.loads(str(ev["sh_pick"]))
            pick_u = pick["u"]
            if pick["raw"] is not None:
                again = mon.pick_score(pick["raw"], ranks, [c for c in rule["chosen"] if c in mon.PICK],
                                       rule["pick_map"])
                if again != pick_u:
                    bad.append(f"{tid}_{lang}/pick_u")
            alarm = mon.alarm(total, rule["dev_tau"], rule["k"], lock, pick_u)
            if not np.array_equal(total, ev["sh_score"]):
                bad.append(f"{tid}_{lang}/score")
            if not np.array_equal(alarm, ev["sh_alarm"]):
                bad.append(f"{tid}_{lang}/alarm")
            ms.append(1000 * ev["sh_seconds"])
            tps.append(row["ticks_per_s"])
            if (tid, lang) in base:
                base_tps.append(base[(tid, lang)])
            flights_n += 1
    allms = np.concatenate(ms) if ms else np.zeros(1)
    out = {"flights": flights_n, "differences": bad, "monitor_ms": {
        "mean": round(float(allms.mean()), 3), "p95": round(float(np.percentile(allms, 95)), 3),
        "p99": round(float(np.percentile(allms, 99)), 3), "max": round(float(allms.max()), 3)},
        "ticks_per_s": round(float(np.mean(tps)), 2) if tps else None,
        "baseline_ticks_per_s": round(float(np.mean(base_tps)), 2) if base_tps else None}
    print(f"shadow: {flights_n} flights, {'all values identical' if not bad else str(len(bad)) + ' differences: ' + ', '.join(bad[:8])}; "
          f"monitor {out['monitor_ms']} ms per tick; {out['ticks_per_s']} ticks/s vs {out['baseline_ticks_per_s']} "
          f"without the monitor")
    (OUT / "shadow_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def pick_table(names):
    out = {}
    for name in names:
        path = OUT / f"{name}.json"
        if path.exists():
            for r in json.loads(path.read_text(encoding="utf-8"))["rows"]:
                out[(r["run"], r["trial"], r["lang"])] = r
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["layers", "h2", "fit", "check", "stream", "shadow"])
    p.add_argument("--runs", nargs="*", default=["config3_shadow_fdev"], help="shadow: the shadow runs")
    p.add_argument("--baseline", nargs="*", default=["config3_fdev"], help="shadow: the same trials without the monitor")
    args = p.parse_args()
    colour_rule = json.loads((OUT / "colour_rule.json").read_text(encoding="utf-8"))["rule"]
    pick_rows = pick_table(["pick_check", "pick_check_checkset"])
    if args.what == "check":
        return cmd_check(colour_rule, pick_rows)
    if args.what == "stream":
        return cmd_stream(FIT_RUNS + CHECK_RUNS)
    if args.what == "shadow":
        return cmd_shadow(args.runs, args.baseline)
    rows = load(FIT_RUNS, colour_rule, pick_rows)
    ranks = fit_ranks(rows)
    prep = Prepared(rows, ranks)
    print(f"fit: {len(rows)} flights, {sum(r['has_render'] for r in rows)} with layer 1 features")
    if args.what == "layers":
        cmd_layers(prep, rows)
    elif args.what == "h2":
        cmd_h2(rows, ranks)
    else:
        cmd_fit(prep, rows, ranks, colour_rule)


if __name__ == "__main__":
    main()
