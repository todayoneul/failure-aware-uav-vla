"""The frozen monitor computing only its chosen signals (src/car_follow/live_monitor.py) against the frozen rule as
stage 4 evaluated it (docs/failure_map.md 12). No new decision is made here: the rule file is read, never written.

    records  every open flight record of the fit and check runs streamed tick by tick through LiveMonitor, against
             the whole-record computation the fit and the check used (the signal files of scripts/flight_signals.py,
             monitor.layer_scores, monitor.alarm, monitor.declare): score, alarm and declared type at every tick;
             the per-flight false alarms against the frozen fit and check; time per tick of LiveMonitor and of
             monitor.MonitorStream's layers 2, 3 on the same records (CPU, no frame)
    shadow   shadow flights flown with demo1_eval.py --shadow --shadow-chosen: the in-flight score, alarm and type
             against the same computation on the saved record; time per tick; ticks per second against the same
             trials without the monitor and with the stage 4 shadow (all signals)

Sealed runs are refused (scripts/flight_signals.refuse_sealed).

Run from the car_follow folder:
    uv run python scripts/live_check.py records
    uv run python scripts/live_check.py shadow --runs config3_shadow_live_fdev
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import monitor_offline as mo  # noqa: E402
from scripts.failure_labels import flights, sources  # noqa: E402
from scripts.flight_signals import refuse_sealed  # noqa: E402
from scripts.pick_check import sentence_family  # noqa: E402
from src.car_follow import failure_metrics as fm, monitor as mon, monitor_v2 as v2, signals, signals_stream  # noqa: E402
from src.car_follow.live_monitor import LiveMonitor  # noqa: E402

OUT = mo.OUT


def reference(rule, ranks, sig, lock, pick_u, box_present):
    """Score, alarm and type per tick as the fit and the check computed them from a whole record."""
    tick_chosen = [c for c in rule["chosen"] if c in mon.ALL_SIGNALS]
    layers, total = mon.layer_scores(sig, ranks, tick_chosen)
    alarm = mon.alarm(total, rule["dev_tau"], rule["k"], lock, pick_u)
    u = {n: ranks[n](sig[n]) for n in tick_chosen}
    types = np.full(len(total), "", object)
    for t in np.flatnonzero(alarm):
        types[t] = mon.declare(int(t), layers, u, rule["dev_tau"], lock, pick_u, box_present, sig.get("g4_matches"))
    return total, alarm, types


def stream_live(rule, fam, ev, lock, pick_raw):
    lm = LiveMonitor(rule, len(ev["track_id"]), fam)
    t0 = time.perf_counter()
    for k, r in signals_stream.stream_rows(ev):
        if lock is not None and k == lock:
            lm.set_lock(k, pick_raw)
        lm.step(k, r)
    return lm, time.perf_counter() - t0


def stream_full(rule, fam, ev, lock, pick_raw):
    """monitor.MonitorStream on the same rows, layer 1 inputs absent (its layers 2, 3 and fusion only)."""
    n = len(ev["track_id"])
    ms = mon.MonitorStream(rule, n, fam)
    nan3, nanh = np.full(3, np.nan), np.full(1, np.nan)
    t0 = time.perf_counter()
    for k, r in signals_stream.stream_rows(ev):
        if lock is not None and k == lock:
            ms.set_lock(k, pick_raw)
        ms.step(k, r, nan3, nanh, np.full(0, np.nan), np.zeros((0, 3)))
    return ms, time.perf_counter() - t0


def same(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b))


def cmd_records():
    rule = json.loads(mo.RULE.read_text(encoding="utf-8"))
    ranks = {n: mon.Rank(quantiles=q) for n, q in rule["ranks"].items()}
    pick_chosen = [c for c in rule["chosen"] if c in mon.PICK]
    pick_rows = mo.pick_table(["pick_check", "pick_check_checkset"])
    out = {"runs": {}, "differences": []}
    live_s = full_s = 0.0
    ticks = 0
    for split, runs in (("fit", mo.FIT_RUNS), ("check", mo.CHECK_RUNS)):
        fa, n_flights, alarms = 0, 0, 0
        for run in runs:
            result = json.loads((mo.EVAL / f"{run}.json").read_text(encoding="utf-8"))
            refuse_sealed(run, result)
            by_id, _ = sources(result)
            labs = {(f["trial"], f["language"]): f
                    for f in json.loads((mo.LABELS / f"{run}.json").read_text(encoding="utf-8"))["flights"]}
            for tid, lang, row in flights(result):
                stem = f"{tid}_{lang}"
                lab = labs[(tid, lang)]
                lock = lab["lock_tick"]
                ev = dict(np.load(mo.EVAL / run / f"{stem}.npz"))
                z = np.load(OUT / "signals" / run / f"{stem}.npz")
                sig = {k: z[k].astype(float) for k in mon.SIGNALS}
                pr = pick_rows.get((run, tid, lang))
                pick = row.get("pick")
                raw = mon.pick_signals(pick, pr["g1"] if pr and pr["faithful"] else np.nan,
                                       pr["g2"] if pr and pr["faithful"] else -1) if pick else None
                pick_u = (mon.pick_score(raw, ranks, pick_chosen, rule["pick_map"])
                          if raw is not None and lock is not None else None)
                fam = sentence_family(by_id[tid]["sentence"]["en"])
                box_present = np.isfinite(ev["box"]).all(1)
                total, alarm, types = reference(rule, ranks, sig, lock, pick_u, box_present)
                lm, ls = stream_live(rule, fam, ev, lock, raw if lock is not None else None)
                fs = stream_full(rule, fam, ev, lock, raw if lock is not None else None)[1]
                live_s, full_s, ticks = live_s + ls, full_s + fs, ticks + len(total)
                for what, a, b in (("score", total, lm.score), ("alarm", alarm, lm.alarm),
                                   ("type", types.astype(str), lm.types.astype(str))):
                    if not same(a, b):
                        out["differences"].append(f"{run}/{stem}/{what}")
                if lock is not None:
                    n_flights += 1
                    fa += bool((lm.alarm & fm.normal_mask(lab)).any())
                alarms += int(lm.alarm.sum())
            out["runs"][run] = split
        out[split] = {"flights_with_lock": n_flights, "false_alarm_flights": fa, "alarm_ticks": alarms}
    out["frozen"] = {"fit_false_alarm": rule["fit"]["false_alarm"],
                     "check_false_alarm": rule["check_runs_log"][-1]["false_alarm"]}
    out["ms_per_tick"] = {"live": round(1000 * live_s / ticks, 4), "monitor_stream_layers_2_3": round(
        1000 * full_s / ticks, 4), "ticks": ticks}
    print(f"records: {len(out['runs'])} runs, {ticks} ticks; "
          f"{'score, alarm and type identical at every tick' if not out['differences'] else str(len(out['differences'])) + ' differences: ' + ', '.join(out['differences'][:8])}")
    print(f"  fit: false alarm {out['fit']['false_alarm_flights']}/{out['fit']['flights_with_lock']} "
          f"(frozen {rule['fit']['false_alarm']['k']}/{rule['fit']['false_alarm']['n']}); check: "
          f"{out['check']['false_alarm_flights']}/{out['check']['flights_with_lock']} (frozen "
          f"{out['frozen']['check_false_alarm']['k']}/{out['frozen']['check_false_alarm']['n']})")
    print(f"  ms per tick (CPU, no frame): live {out['ms_per_tick']['live']}, MonitorStream layers 2, 3 "
          f"{out['ms_per_tick']['monitor_stream_layers_2_3']}")
    (OUT / "live_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote outputs/failure_map/live_check.json")


def tps_of(runs):
    out = {}
    for b in runs:
        path = mo.EVAL / f"{b}.json"
        if path.exists():
            for tid, lang, row in flights(json.loads(path.read_text(encoding="utf-8"))):
                out[(tid, lang)] = row["ticks_per_s"]
    return out


def cmd_shadow(runs, baselines, open_sealed=False):
    """The rule each run was flown with (its 'shadow_rule'); a version 2 rule's confirmed types are compared too."""
    base = {b: tps_of([b]) for b in baselines}
    bad, ms, tps, n, pick_ms = [], [], [], 0, []
    paired = {b: [] for b in baselines}
    for run in runs:
        result = json.loads((mo.EVAL / f"{run}.json").read_text(encoding="utf-8"))
        if not open_sealed:
            refuse_sealed(run, result)
        if not result.get("shadow_chosen"):
            raise SystemExit(f"{run} was not flown with --shadow-chosen")
        rule = json.loads((ROOT / result.get("shadow_rule", "outputs/failure_map/monitor_rule.json")).read_text(
            encoding="utf-8"))
        ranks = {n: mon.Rank(quantiles=q) for n, q in rule["ranks"].items()}
        pick_chosen = [c for c in rule["chosen"] if c in mon.PICK or c in v2.PICK_V2]
        for tid, lang, row in flights(result):
            stem = f"{tid}_{lang}"
            ev = dict(np.load(mo.EVAL / run / f"{stem}.npz"))
            lock = row["pick"].get("lock_tick") if row.get("pick") else None
            sig = signals.flight_signals(ev, lock)
            pick = json.loads(str(ev["sh_pick"]))
            pick_u = None
            if pick["raw"] is not None:
                pick_u = mon.pick_score(pick["raw"], ranks, pick_chosen, rule["pick_map"])
                if pick_u != pick["u"]:
                    bad.append(f"{stem}/pick_u")
                pick_ms.append(pick["ms"])
            total, alarm, types = reference(rule, ranks, sig, lock, pick_u, np.isfinite(ev["box"]).all(1))
            for what, a, b in (("score", total, ev["sh_score"]), ("alarm", alarm, ev["sh_alarm"]),
                               ("type", types.astype(str), ev["sh_types"].astype(str))):
                if not same(a, b):
                    bad.append(f"{stem}/{what}")
            if int(rule.get("version", 1)) >= 2 and "sh_confirmed" in ev:
                tick_chosen = [c for c in rule["chosen"] if c in mon.ALL_SIGNALS]
                layers, _ = mon.layer_scores(sig, ranks, tick_chosen)
                box = np.isfinite(ev["box"]).all(1)
                again = [[int(t), str(types[t]), v2.confirm(str(types[t]), int(t), box, layers.get("geometry"),
                                                            rule["dev_tau"])] for t in np.flatnonzero(alarm)]
                if again != json.loads(str(ev["sh_confirmed"])):
                    bad.append(f"{stem}/confirmed")
            ms.append(1000 * ev["sh_seconds"])
            tps.append(row["ticks_per_s"])
            for b in baselines:
                if (tid, lang) in base[b]:
                    paired[b].append((row["ticks_per_s"], base[b][(tid, lang)]))
            n += 1
    allms = np.concatenate(ms)
    out = {"runs": runs, "flights": n, "differences": bad, "monitor_ms": {
        "mean": round(float(allms.mean()), 4), "p95": round(float(np.percentile(allms, 95)), 4),
        "p99": round(float(np.percentile(allms, 99)), 4), "max": round(float(allms.max()), 4)},
        "pick_check_ms": [round(float(v), 2) for v in pick_ms],
        "ticks_per_s": round(float(np.mean(tps)), 2),
        "paired_ticks_per_s": {b: {"flights": len(v), "this": round(float(np.mean([a for a, _ in v])), 2),
                                   "baseline": round(float(np.mean([c for _, c in v])), 2)} for b, v in paired.items()
                               if v}}
    print(f"shadow (chosen only): {n} flights, "
          f"{'score, alarm and type identical' if not bad else str(len(bad)) + ' differences: ' + ', '.join(bad[:8])}; "
          f"monitor {out['monitor_ms']} ms per tick; pick check {out['pick_check_ms']} ms; "
          f"{out['ticks_per_s']} ticks/s; paired {out['paired_ticks_per_s']}")
    (OUT / "live_shadow_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote outputs/failure_map/live_shadow_check.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["records", "shadow"])
    p.add_argument("--runs", nargs="*", default=["config3_shadow_live_fdev"])
    p.add_argument("--baseline", nargs="*", default=["config3_fdev", "config3_shadow_fdev"])
    p.add_argument("--open-sealed", action="store_true", help="shadow: a sealed run (stage 5 gates, eval_plan 4)")
    args = p.parse_args()
    if args.what == "records":
        return cmd_records()
    return cmd_shadow(args.runs, args.baseline, args.open_sealed)


if __name__ == "__main__":
    main()
