"""Stage 5 (docs/eval_plan.md): the comparators' rule, the sealed calibration, and the sealed main evaluation, on
flight records. No simulator.

    rule       write outputs/failure_map/eval_rule.json once: the comparators of eval_plan table 1, the rank
               distributions of every signal from the open fit flights' normal ticks (pick signals from their right
               picks), each comparator's pick map, alpha, L, k and the code hashes. Monitor v2 keeps its own frozen
               ranks and pick map (monitor_rule_v2.json).
    calibrate  the calibration runs: per comparator, trial-level conformal risk control (calibrate.calibrate) on the
               normal stretch, with the strict rate. Written once into eval_rule.json.
    report     any runs (main once, or open runs for a dry run): per comparator at its calibrated threshold,
               failure_metrics.summarize with the declared types. --once writes eval_main.json and refuses a second
               run.

Sealed runs need --open-sealed (the user's permission of 2026-11-30, docs/eval_plan.md).

Run from the car_follow folder:
    uv run python scripts/eval_stage5.py rule
    uv run python scripts/eval_stage5.py calibrate --runs config3_fcal --open-sealed
    uv run python scripts/eval_stage5.py report --runs config3_fmain --open-sealed --once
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
from scripts import monitor_offline as mo  # noqa: E402
from scripts import monitor_v2 as mv2  # noqa: E402
from scripts.failure_labels import flights  # noqa: E402
from scripts.flight_signals import refuse_sealed  # noqa: E402
from src.car_follow import calibrate as cal, failure_metrics as fm, monitor as mon, monitor_v2 as v2  # noqa: E402
from src.car_follow import signals  # noqa: E402

OUT = mo.OUT
EVAL_RULE = OUT / "eval_rule.json"
MAIN_OUT = OUT / "eval_main.json"
ALPHA, K = 0.10, 1
SELF = ["score_low", "assoc_cost"]
KIN = ["unmatched_s", "unmatched_ratio", "innov_ratio", "est_jump_m", "near_det_m", "pred_off_box", "box_shape",
       "tracks_in_gate", "near_ratio", "cross_risk"]
GEO = ["depth_out_deg", "edge_close_px"]
GROUND_PICK, SELF_PICK = ["pick_g1c", "pick_g2c_zero"], ["vlm_low_conf"]
ALL = SELF + KIN + GEO + GROUND_PICK + SELF_PICK
COMPARATORS = {
    "self_only": SELF + SELF_PICK,
    "kinematic_only": KIN,
    "geometry_only": GEO,
    "grounding_only": GROUND_PICK,
    "all_layers": ALL,
    "all_minus_grounding": [s for s in ALL if s not in GROUND_PICK],
    "all_minus_kinematic": [s for s in ALL if s not in KIN],
    "all_minus_geometry": [s for s in ALL if s not in GEO],
    "all_minus_self": [s for s in ALL if s not in SELF + SELF_PICK],
}
DECLARED_AS = {"first_pick": "first_pick", "loss": "loss", "loss_view": "loss", "silent": "switch_box",
               "identity_unknown": "switch_box"}
CODE = ("scripts/eval_stage5.py", "scripts/monitor_v2.py", "src/car_follow/monitor.py", "src/car_follow/monitor_v2.py",
        "src/car_follow/signals.py", "src/car_follow/calibrate.py", "src/car_follow/failure_metrics.py",
        "src/car_follow/labels.py")


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def pick_names(chosen):
    return [c for c in chosen if c in mon.PICK or c in v2.PICK_V2]


def tick_names(chosen):
    return [c for c in chosen if c in mon.ALL_SIGNALS]


def scores(f, chosen, ranks, pick_map):
    """(per-tick score, layers, pick u or None) of a comparator on a flight."""
    tn = tick_names(chosen)
    if tn:
        layers, total = mon.layer_scores(f.sig, ranks, tn)
    else:
        layers, total = {}, np.zeros(len(f.normal))
    pu = None
    pn = pick_names(chosen)
    if pn and f.pick_raw is not None and f.lock is not None:
        raw = {n: f.pick_raw.get(n, np.nan) for n in pn}
        pu = mon.pick_score(raw, ranks, pn, pick_map)
    return total, layers, pu


def flight_score(f, total, pu, strict=False):
    mask = fm.normal_mask(f.lab, len(total), strict=strict)
    v = cal.flight_score(total, mask, K)
    if pu is not None and f.lock < len(mask) and mask[f.lock]:
        v = max(v, pu)
    return v


def comparators(rule):
    """{name: (chosen, ranks, pick_map, version)} with monitor v2 first."""
    v2rule = json.loads(mv2.RULE_V2.read_text(encoding="utf-8"))
    out = {"monitor_v2": (v2rule["chosen"], mv2.ranks_of(v2rule), v2rule["pick_map"], 2)}
    ranks = {n: mon.Rank(quantiles=q) for n, q in rule["ranks"].items()}
    for name, chosen in rule["comparators"].items():
        out[name] = (chosen, ranks, rule["pick_maps"][name], 1)
    return out


def adoption(check, fa_max=0.20):
    """eval_plan 2: v2 is used when its per-flight false alarm share is at most 20% and no failure group has fewer
    v2 detections than v1; otherwise v1 (all_layers)."""
    if isinstance(check, list):
        if len(check) != 1:
            raise SystemExit(f"expected one check on the new open trials, found {len(check)}")
        check = check[0]
    v1, v2 = check["v1"], check["v2"]
    fa_ok = v2["false_alarm"]["rate"] <= fa_max
    groups = {g: (v1["groups"][g]["rate"]["k"], v2["groups"][g]["rate"]["k"]) for g in v2["groups"]}
    det_ok = all(b >= a for a, b in groups.values())
    return {"primary": "monitor_v2" if fa_ok and det_ok else "all_layers", "check_runs": check["runs"],
            "v2_false_alarm": v2["false_alarm"], "detections_v1_v2": groups,
            "false_alarm_ok": fa_ok, "detections_ok": det_ok}


def cmd_rule():
    if EVAL_RULE.exists():
        raise SystemExit(f"{EVAL_RULE.name} exists: written once")
    v1 = json.loads(mo.RULE.read_text(encoding="utf-8"))
    fit = mv2.load_fit(v1["colour_rule"], mo.pick_table(["pick_check", "pick_check_checkset"]))
    ranks = {}
    for name in mon.SIGNALS:
        vals = [f.sig[name][f.normal] for f in fit if f.lock is not None]
        ranks[name] = mon.Rank(np.concatenate(vals))
    for name in ("pick_g1c", "pick_g2c_zero", "vlm_low_conf"):
        vals = [f.pick_raw[name] for f in fit if f.pick_raw and f.right_pick and np.isfinite(f.pick_raw[name])]
        ranks[name] = mon.Rank(vals)
    pick_maps = {}
    for name, chosen in COMPARATORS.items():
        tn = tick_names(chosen)
        mx = []
        for f in fit:
            if f.lock is None or not f.normal.any():
                continue
            mx.append(float(mon.layer_scores(f.sig, ranks, tn)[1][f.normal].max()) if tn else 0.0)
        pick_maps[name] = sorted(mx) if tn else []   # no tick signals: the pick u itself (amendment 1)
    v2rule = json.loads(mv2.RULE_V2.read_text(encoding="utf-8"))
    check = v2rule.get("check_runs_log")
    if not check:
        raise SystemExit("monitor_v2.py check has not been run on the new open trials (eval_plan 2)")
    adopted = adoption(check)
    print("adoption:", json.dumps(adopted))
    rule = {"plan": "docs/eval_plan.md", "primary": adopted["primary"], "adoption": adopted,
            "alpha": ALPHA, "k": K, "lead_s": fm.L_S, "comparators": COMPARATORS,
            "fit_runs": list(mo.FIT_RUNS), "ranks": {n: r.q.tolist() for n, r in ranks.items()},
            "pick_maps": pick_maps, "declared_as": DECLARED_AS, "monitor_v2_rule": "monitor_rule_v2.json",
            "code_sha256": {p: sha(p) for p in CODE}, "calibration": None}
    EVAL_RULE.write_text(json.dumps(rule, indent=1, default=float), encoding="utf-8")
    print(f"wrote {EVAL_RULE.name}: {len(COMPARATORS) + 1} comparators, ranks of {len(ranks)} signals")


def load(runs, open_sealed):
    out = []
    for run in runs:
        result = json.loads((mo.EVAL / f"{run}.json").read_text(encoding="utf-8"))
        if not open_sealed:
            refuse_sealed(run, result)
        labs = {(f["trial"], f["language"]): f
                for f in json.loads((mo.LABELS / f"{run}.json").read_text(encoding="utf-8"))["flights"]}
        for tid, lang, row in flights(result):
            ev = dict(np.load(mo.EVAL / run / f"{tid}_{lang}.npz"))
            lab = labs[(tid, lang)]
            pick = json.loads(str(ev["sh_pick"]))["raw"] if "sh_pick" in ev else None
            p = row.get("pick")
            out.append(mv2.Flight(run, tid, lang, lab, signals.flight_signals(ev, lab["lock_tick"]), pick,
                                  np.isfinite(ev["box"]).all(1), bool(p and p["right"] and p.get("track_started",
                                                                                                    True))))
    return out


def check_code(rule):
    bad = [p for p, h in rule["code_sha256"].items() if sha(p) != h]
    if bad:
        raise SystemExit(f"code changed since eval_rule.json was written: {bad}")


def calibrate_one(chosen, ranks, pmap, by_trial, alpha):
    normal, strict = [], []
    for fs in by_trial.values():
        n_, s_ = [], []
        for f in fs:
            if f.lock is None:
                continue
            total, _, pu = scores(f, chosen, ranks, pmap)
            n_.append(flight_score(f, total, pu))
            s_.append(flight_score(f, total, pu, strict=True))
        if n_:
            normal.append(n_)
            strict.append(s_)
    return cal.calibrate(normal, strict, alpha)


def cmd_amend_grounding(open_sealed):
    """Amendment 1 (docs/eval_plan.md 6), before the main evaluation is opened: a comparator without tick signals
    ('grounding_only') had a pick map of zeros (the normal flights' maximum tick score is 0 when there are no tick
    signals), so its pick score was always 0 and it was the same as no monitor. Its pick map becomes empty (the pick
    u itself) and only its threshold is calibrated again on the same calibration runs. The other comparators, the
    ranks and monitor v2 are unchanged. Run once."""
    if MAIN_OUT.exists():
        raise SystemExit("the main evaluation is already computed: no amendment")
    rule = json.loads(EVAL_RULE.read_text(encoding="utf-8"))
    if rule["calibration"] is None:
        raise SystemExit("calibrate first")
    if any(a.get("id") == 1 for a in rule.get("amendments", [])):
        raise SystemExit("amendment 1 is already applied")
    bad = [p for p, h in rule["code_sha256"].items() if sha(p) != h and p != "scripts/eval_stage5.py"]
    if bad:
        raise SystemExit(f"code other than eval_stage5.py changed: {bad}")
    fixed = [n for n, chosen in rule["comparators"].items() if not tick_names(chosen)]
    runs = rule["calibration"]["runs"]
    fl = load(runs, open_sealed)
    by_trial = {}
    for f in fl:
        by_trial.setdefault(f.tid, []).append(f)
    old = {n: {"pick_map_max": max(rule["pick_maps"][n], default=None),
               "calibration": rule["calibration"]["comparators"][n]} for n in fixed}
    ranks = {n: mon.Rank(quantiles=q) for n, q in rule["ranks"].items()}
    for n in fixed:
        rule["pick_maps"][n] = []
        c = calibrate_one(rule["comparators"][n], ranks, [], by_trial, rule["alpha"])
        rule["calibration"]["comparators"][n] = c
        t = c["threshold"]
        print(f"  {n:20} tau {t['tau']:.6f} (risk {t['risk']}, bound {t['bound']}, n {t['n']}), strict risk "
              f"{c['strict_risk_at_threshold']}, strict tau {c['strict_threshold']['tau']:.6f}")
    rule.setdefault("amendments", []).append({
        "id": 1, "date": "2026-12-01", "comparators": fixed, "before_main": True,
        "reason": "no tick signals, so the pick map was all zeros and the pick score always 0 (same as no monitor); "
                  "the pick u itself is used and only this threshold is calibrated again",
        "old": old, "old_code_sha256": {"scripts/eval_stage5.py": rule["code_sha256"]["scripts/eval_stage5.py"]}})
    rule["code_sha256"]["scripts/eval_stage5.py"] = sha("scripts/eval_stage5.py")
    EVAL_RULE.write_text(json.dumps(rule, indent=1, default=float), encoding="utf-8")
    print(f"amendment 1 written into {EVAL_RULE.name}")


def cmd_calibrate(runs, open_sealed):
    rule = json.loads(EVAL_RULE.read_text(encoding="utf-8"))
    check_code(rule)
    if rule["calibration"] is not None:
        raise SystemExit("the calibration was already run (eval_rule.json): it is opened once")
    fl = load(runs, open_sealed)
    by_trial = {}
    for f in fl:
        by_trial.setdefault(f.tid, []).append(f)
    res = {"runs": runs, "trials": len(by_trial), "flights": len(fl), "comparators": {}}
    for name, (chosen, ranks, pmap, _) in comparators(rule).items():
        res["comparators"][name] = c = calibrate_one(chosen, ranks, pmap, by_trial, rule["alpha"])
        t = c["threshold"]
        print(f"  {name:20} tau {t['tau']:.6f} (risk {t['risk']}, bound {t['bound']}, n {t['n']}), strict risk "
              f"{c['strict_risk_at_threshold']}, strict tau {c['strict_threshold']['tau']:.6f}")
    rule["calibration"] = res
    EVAL_RULE.write_text(json.dumps(rule, indent=1, default=float), encoding="utf-8")
    print(f"calibration written into {EVAL_RULE.name}")


def cmd_report(runs, open_sealed, once):
    rule = json.loads(EVAL_RULE.read_text(encoding="utf-8"))
    check_code(rule)
    if rule["calibration"] is None:
        raise SystemExit("calibrate first")
    if once and MAIN_OUT.exists():
        raise SystemExit(f"{MAIN_OUT.name} exists: the main evaluation is computed once")
    fl = load(runs, open_sealed)
    out = {"runs": runs, "flights": len(fl), "comparators": {}}
    rows_none = []
    for name, (chosen, ranks, pmap, version) in comparators(rule).items():
        tau = rule["calibration"]["comparators"][name]["threshold"]["tau"]
        rows, trial_of = [], []
        for f in fl:
            total, layers, pu = scores(f, chosen, ranks, pmap)
            alarm = mon.alarm(total, tau, K, f.lock, pu) if math.isfinite(tau) else np.zeros(len(total), bool)
            r = fm.flight_metrics(f.lab, alarm)
            if r["failure"] is not None and r["detected"]:
                a = next(int(t) for t in np.flatnonzero(alarm) if t >= _window_lo(f))
                u = {n: ranks[n](f.sig[n]) for n in tick_names(chosen)}
                d = mon.declare(a, layers, u, tau, f.lock, pu, f.box_present, None)
                if version >= 2:
                    d = v2.confirm(d, a, f.box_present, layers.get("geometry"), tau)
                r["declared"] = DECLARED_AS[d]
            rows.append(r)
            trial_of.append(f.tid)
            if name == "monitor_v2":
                rows_none.append(fm.flight_metrics(f.lab, np.zeros(len(total), bool)))
        out["comparators"][name] = {"tau": tau, "summary": fm.summarize(rows, trial_of)}
    out["comparators"]["no_monitor"] = {"tau": None, "summary": fm.summarize(rows_none,
                                                                             [f.tid for f in fl])}
    for name, v in out["comparators"].items():
        s = v["summary"]
        print(f"{name:20} FA {s['false_alarm']['k']}/{s['false_alarm']['n']} (strict {s['false_alarm_strict']['k']}); "
              + "; ".join(f"{g} {s['by_group'][g]['detected']['k']}/{s['by_group'][g]['detected']['n']}"
                          + (f" type {s['by_group'][g]['type_accuracy']['k']}/{s['by_group'][g]['type_accuracy']['n']}"
                             if "type_accuracy" in s["by_group"][g] else "")
                          + (f" wrong {s['by_group'][g]['wrong_follow_s']['total']} s"
                             if s["by_group"][g]["wrong_follow_s"] else "")
                          for g in fm.FAILURE_GROUPS))
    path = MAIN_OUT if once else OUT / f"eval_report_{'_'.join(runs)}.json"
    path.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"wrote {path.name}")


def _window_lo(f):
    """The detection window's start (failure_metrics.flight_metrics)."""
    t = f.lab["t_fail_tick"]
    lo = max(0, t - fm._ticks(fm.L_S))
    if f.lab["lock_tick"] is not None and f.lab["failure"] != "first_pick":
        lo = max(lo, f.lab["lock_tick"])
    return lo


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["rule", "calibrate", "amend-grounding", "report"])
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--open-sealed", action="store_true")
    p.add_argument("--once", action="store_true", help="report: the main evaluation (written once)")
    args = p.parse_args()
    if args.what == "rule":
        return cmd_rule()
    if args.what == "calibrate":
        return cmd_calibrate(args.runs, args.open_sealed)
    if args.what == "amend-grounding":
        return cmd_amend_grounding(args.open_sealed)
    return cmd_report(args.runs, args.open_sealed, args.once)


if __name__ == "__main__":
    main()
