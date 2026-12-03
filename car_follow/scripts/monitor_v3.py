"""Monitor v3 (src/car_follow/monitor_v3.py, docs/failure_map.md 14): v2 at its calibrated threshold plus the extra
rule for the estimate switch. Decided on open dev flights only; checked once on new open flights. No simulator.
Sealed runs are refused (the sealed main and calibration results are not used for tuning).

    freeze  write outputs/failure_map/monitor_rule_v3.json once: the extra rule's parameters, how they were chosen,
            v2 and v3 on the open dev flights, the check runs named before they are flown, and the code hashes.
    check   v2 and v3 on the named check runs (flown with demo1_eval.py and labelled with failure_labels.py), once:
            per-flight false alarm, detection per failure group and per silent kind (any time and within 5 s of
            t_fail), declared types, and the extra rule's time per tick. Logged in the rule file. After the numbers
            are written, the estimate error at each new false alarm is described from the simulator (post hoc).

Run from the car_follow folder:
    uv run python scripts/monitor_v3.py freeze [--dry]
    uv run python scripts/monitor_v3.py check
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import monitor_offline as mo, monitor_v2 as m2  # noqa: E402
from scripts.failure_labels import sources  # noqa: E402
from src.car_follow import failure_metrics as fm, monitor as mon, monitor_v2 as v2, monitor_v3 as v3  # noqa: E402

OUT = mo.OUT
RULE_V3 = OUT / "monitor_rule_v3.json"
EVAL_RULE = OUT / "eval_rule.json"
DEV_FIT = ("config3_fdev", "config3_fdevx")
DEV_OTHER = ("config3_frep1_fdev", "config3_frep1_fdevx", "config3_frep2_fdev", "config3_frep2_fdevx",
             "config3_a2_tight_rate", "config3_tight_queue", "config3_open2_a2", "config3_open2_mix", "config3_faux",
             "config3_final_confirm_rates_nvidia")
CHECK_RUNS = ("config3_open3_a2", "config3_open3_mix")
CODE = ("src/car_follow/monitor_v3.py", "scripts/monitor_v3.py", "src/car_follow/monitor_v2.py",
        "src/car_follow/monitor.py", "src/car_follow/signals.py", "scripts/monitor_v2.py")
SILENT_KINDS = ("switch_estimate", "switch_box", "drift")


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def v2_rule():
    """The v2 rule at the threshold the sealed calibration gave it (eval_rule.json), as the main evaluation used."""
    rule = json.loads(m2.RULE_V2.read_text(encoding="utf-8"))
    ev = json.loads(EVAL_RULE.read_text(encoding="utf-8"))
    rule["tau"] = ev["calibration"]["comparators"]["monitor_v2"]["threshold"]["tau"]
    return rule


def load(runs, fit=False):
    if fit:
        v1 = json.loads(mo.RULE.read_text(encoding="utf-8"))
        fl = [f for f in m2.load_fit(v1["colour_rule"], mo.pick_table(["pick_check", "pick_check_checkset"]))
              if f.run in runs]
    else:
        fl = m2.load_runs(list(runs))
    for f in fl:
        f.record = dict(np.load(mo.EVAL / f.run / f"{f.tid}_{f.lang}.npz"))
    return fl


def alarms(f, rule, ranks, params=None):
    """v2 alarm, its types, the extra alarm, the extra rule's seconds per tick, and v3's alarm and types."""
    a2, pu, types2, tau = m2.run_monitor(f, rule, ranks)
    t0 = time.perf_counter()
    extra, _ = v3.extra_alarm(f.record, f.lock, params)
    per_tick = (time.perf_counter() - t0) / max(1, len(extra))
    a3 = a2 | extra[:len(a2)]
    types3 = dict(types2)
    for t in np.flatnonzero(a3 & ~a2):
        types3[int(t)] = ("silent", v2.confirm("silent", int(t), f.box_present, None, tau))
    return a2, types2, extra, per_tick, a3, types3


def summarize(fl, which, cache):
    res = {"flights": len(fl), "groups": {}, "silent_kinds": {}}
    fa = [bool((cache[id(f)][which][0] & f.normal).any()) for f in fl if f.lock is not None]
    res["false_alarm"] = fm._rate(sum(fa), len(fa))
    for g in m2.GROUPS:
        members = [f for f in fl if f.group == g]
        det = det5 = 0
        decl, delays = {}, []
        for f in members:
            alarm, types = cache[id(f)][which]
            lo, hi = f.win
            hits = np.flatnonzero(alarm[lo:hi])
            if len(hits):
                a = lo + int(hits[0])
                det += 1
                det5 += a <= f.lab["t_fail_tick"] + fm._ticks(5.0)
                delays.append((a - f.lab["t_fail_tick"]) * mon.DT)
                t = types[a][1]
                decl[t] = decl.get(t, 0) + 1
        right = sum(v for t, v in decl.items() if mon.TYPE_GROUP[t] == g)
        res["groups"][g] = {"rate": fm._rate(det, len(members)), "within_5s": fm._rate(det5, len(members)),
                            "delay_s_median": round(float(np.median(delays)), 2) if delays else None,
                            "declared": dict(sorted(decl.items())),
                            "type_accuracy": fm._rate(right, sum(decl.values()))}
    for kind in SILENT_KINDS:
        members = [f for f in fl if f.lab["failure"] == kind]
        det = sum(bool(cache[id(f)][which][0][f.win[0]:f.win[1]].any()) for f in members)
        res["silent_kinds"][kind] = fm._rate(det, len(members))
    return res


def run_all(fl, rule, ranks, params=None):
    cache, ticks = {}, []
    for f in fl:
        a2, t2, extra, per_tick, a3, t3 = alarms(f, rule, ranks, params)
        cache[id(f)] = {"v2": (a2, t2), "v3": (a3, t3), "extra": extra}
        ticks.append(per_tick)
    return {"v2": summarize(fl, "v2", cache), "v3": summarize(fl, "v3", cache),
            "extra_ms_per_tick_mean": round(1000 * float(np.mean(ticks)), 4)}, cache


def show(label, r):
    print(f"{label}: {r['flights']} flights, false alarm {r['false_alarm']['k']}/{r['false_alarm']['n']} "
          f"({r['false_alarm']['rate']:.3f})")
    for g, v in r["groups"].items():
        print(f"  {g:10} detected {v['rate']['k']}/{v['rate']['n']} (5 s {v['within_5s']['k']}), types "
              f"{v['declared']} -> {v['type_accuracy']['k']}/{v['type_accuracy']['n']}")
    print("  silent kinds", {k: f"{v['k']}/{v['n']}" for k, v in r["silent_kinds"].items()})


def cmd_freeze(dry=False):
    if RULE_V3.exists():
        raise SystemExit(f"{RULE_V3.relative_to(ROOT)} exists: v3 is frozen once")
    rule = v2_rule()
    ranks = m2.ranks_of(rule)
    fl = load(DEV_FIT, fit=True) + load(DEV_OTHER)
    res, _ = run_all(fl, rule, ranks)
    show("open dev, v2", res["v2"])
    show("open dev, v3", res["v3"])
    if dry:
        return
    out = {"version": v3.VERSION, "params": v3.PARAMS, "v2_tau": rule["tau"], "dev_runs": list(DEV_FIT + DEV_OTHER),
           "dev": res, "check_runs": list(CHECK_RUNS),
           "selection": ("grid on the open dev flights (jump 1.0-2.25 m, separation 2.0-2.75 m, persistence 1-3 "
                         "ticks), v3 = v2 at its calibrated threshold OR the extra rule. Rule stated before the grid: "
                         "most silent failures detected with the dev per-flight false alarm at most 10%. The strict "
                         "maximum (60/61) sat at 9.4-10.3% false alarm, next to the line, so the centre of the "
                         "59/61 plateau at separation 2.5 m (jump 1.0-1.5 m) was taken: jump 1.25 m, separation "
                         "2.5 m, 1 tick. Grid numbers used the nearest track's hit count; the frozen code takes the "
                         "nearest track with at least 20 hits (the numbers above are the frozen code's). The check "
                         "trials (open3, generator seeds offset 6000) were generated before the grid was run and "
                         "had not been flown when this file was written."),
           "code_sha256": {p: sha(p) for p in CODE}, "check_runs_log": []}
    RULE_V3.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"wrote {RULE_V3.relative_to(ROOT)}")


def describe_new_false_alarms(fl, cache):
    """Post hoc (after the numbers): the estimate's distance to the true target at each flight's first alarm in the
    normal stretch that v3 raises and v2 does not."""
    out, srcs = [], {}
    for f in fl:
        if f.lock is None:
            continue
        a2, a3 = cache[id(f)]["v2"][0], cache[id(f)]["v3"][0]
        if (a2 & f.normal).any() or not (a3 & f.normal).any():
            continue
        if f.run not in srcs:
            srcs[f.run] = sources(json.loads((mo.EVAL / f"{f.run}.json").read_text(encoding="utf-8")))
        rec = np.load(srcs[f.run][1] / f"{f.tid}.npz")
        t = int(np.flatnonzero(a3 & f.normal)[0])
        err = float(np.linalg.norm(f.record["est_pos"][t, :2] - rec["pos"][t, 0, :2]))
        out.append({"trial": f.tid, "language": f.lang, "t_s": round(t * mon.DT, 2), "estimate_error_m": round(err, 2),
                    "condition": f.lab.get("conditions", {}).get("condition")})
    return out


def cmd_check():
    rule3 = json.loads(RULE_V3.read_text(encoding="utf-8"))
    bad = [p for p, h in rule3["code_sha256"].items() if sha(p) != h]
    if bad:
        raise SystemExit(f"code changed since the freeze: {bad}")
    if rule3["check_runs_log"]:
        raise SystemExit("the check on the new open flights was run already (once)")
    rule = v2_rule()
    if abs(rule["tau"] - rule3["v2_tau"]) > 0:
        raise SystemExit("v2 threshold differs from the frozen one")
    fl = load(rule3["check_runs"])
    res, cache = run_all(fl, rule, m2.ranks_of(rule), rule3["params"])
    show(f"check {rule3['check_runs']}, v2", res["v2"])
    show(f"check {rule3['check_runs']}, v3", res["v3"])
    print(f"extra rule {res['extra_ms_per_tick_mean']} ms per tick")
    res["new_false_alarms_post_hoc"] = describe_new_false_alarms(fl, cache)
    rule3["check_runs_log"].append({"runs": rule3["check_runs"], "date": time.strftime("%Y-%m-%d %H:%M"), **res})
    RULE_V3.write_text(json.dumps(rule3, indent=1, default=float), encoding="utf-8")
    for x in res["new_false_alarms_post_hoc"]:
        print("  new false alarm", x)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["freeze", "check"])
    p.add_argument("--dry", action="store_true", help="freeze: print the dev numbers without writing")
    args = p.parse_args()
    return cmd_freeze(args.dry) if args.what == "freeze" else cmd_check()


if __name__ == "__main__":
    main()
