"""Monitor v2 (src/car_follow/monitor_v2.py, docs/failure_map.md 13): fit on the open fit flights, freeze, and check
once on new open flights, next to the frozen v1 on the same flights. No simulator. Sealed runs are refused.

    fit    the v1 rule with pick_g1 replaced by pick_g1c (ranks fitted on the fit flights' right picks, from the
           drawn-again pick frames of scripts/render_evidence.py pick) and the type confirmed DEFER_S after the
           alarm; the dev threshold again at 10% per-flight false alarm on the fit flights. Writes
           outputs/failure_map/monitor_rule_v2.json once, with the code hashes.
    check  v1 and v2 on open runs flown with demo1_eval.py --shadow monitor_rule_v2.json --shadow-chosen (their
           in-flight pick signals carry both versions), labels from scripts/failure_labels.py: per-flight false
           alarm, detection per failure group (within 5 s of t_fail and in the whole window), the pick check on the
           first-pick group and on right picks, type accuracy. Each run of 'check' is logged in the rule file.

Run from the car_follow folder:
    uv run python scripts/monitor_v2.py fit
    uv run python scripts/monitor_v2.py check --runs config3_open2
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import monitor_offline as mo  # noqa: E402
from scripts.failure_labels import flights, sources  # noqa: E402
from scripts.flight_signals import refuse_sealed  # noqa: E402
from scripts.pick_check import sentence_family  # noqa: E402
from src.car_follow import colour_check as cc, failure_metrics as fm, monitor as mon, monitor_v2 as v2  # noqa: E402
from src.car_follow import signals  # noqa: E402

OUT = mo.OUT
RULE_V2 = OUT / "monitor_rule_v2.json"
CODE = ("src/car_follow/monitor_v2.py", "src/car_follow/live_monitor.py", "src/car_follow/monitor.py",
        "src/car_follow/signals.py", "src/car_follow/signals_stream.py", "src/car_follow/colour_check.py",
        "src/car_follow/shadow.py", "scripts/monitor_v2.py")
GROUPS = ("silent", "loss", "first_pick")


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def v2_pick_from_render(run, stem, pick, fam, colour_rule):
    """pick_g1c and G2c from the drawn-again pick frame (faithful frames only, as scripts/pick_check.py)."""
    drawn = json.loads((OUT / "render" / run / "pick.json").read_text(encoding="utf-8"))
    if not drawn.get(stem, {}).get("faithful"):
        return None
    rgb = np.asarray(Image.open(OUT / "render" / run / "pick" / f"{stem}.png").convert("RGB"))
    feats = [cc.box_features(rgb, b, colour_rule) for b in pick["boxes"]]
    ok = v2.compatible(fam)
    g2c = sum(cc.family(f, colour_rule) in ok for f in feats)
    return v2.pick_signals(pick, v2.mismatch_compat(feats[pick["top"]], fam, colour_rule), g2c)


class Flight:
    """One flight's per-tick u of the chosen tick signals, its pick raw signals, labels and windows."""

    def __init__(self, run, tid, lang, lab, sig, pick_raw, box_present, right_pick):
        self.run, self.tid, self.lang, self.lab = run, tid, lang, lab
        self.sig, self.pick_raw, self.box_present, self.right_pick = sig, pick_raw, box_present, right_pick
        self.lock = lab["lock_tick"]
        self.normal = fm.normal_mask(lab)
        self.group = fm.group_of(lab["failure"]) if lab["failure"] else None
        self.win = None
        if lab["t_fail_tick"] is not None:
            t = lab["t_fail_tick"]
            lo = max(0, t - fm._ticks(fm.L_S))
            if self.lock is not None and lab["failure"] != "first_pick":
                lo = max(lo, self.lock)
            self.win = (lo, lab["ticks"] if lab["recovered_tick"] is None else lab["recovered_tick"])


def run_monitor(f, rule, ranks):
    """(alarm per tick, pick u, alarm types {tick: (declared, confirmed)}) of a rule on a flight."""
    tick_chosen = [c for c in rule["chosen"] if c in mon.ALL_SIGNALS]
    pick_chosen = [c for c in rule["chosen"] if c in mon.PICK or c in v2.PICK_V2]
    layers, total = mon.layer_scores(f.sig, ranks, tick_chosen)
    pu = None
    if f.pick_raw is not None and f.lock is not None and all(c in f.pick_raw for c in pick_chosen):
        pu = mon.pick_score(f.pick_raw, ranks, pick_chosen, rule["pick_map"])
    tau = rule["tau"] if "tau" in rule else rule["dev_tau"]
    alarm = mon.alarm(total, tau, rule["k"], f.lock, pu)
    u = {n: ranks[n](f.sig[n]) for n in tick_chosen}
    types = {}
    for t in np.flatnonzero(alarm):
        d = mon.declare(int(t), layers, u, tau, f.lock, pu, f.box_present, None)
        c = v2.confirm(d, int(t), f.box_present, layers.get("geometry"), tau) if rule.get("version", 1) >= 2 else d
        types[int(t)] = (d, c)
    return alarm, pu, types, tau


def evaluate(flights_, rule, ranks):
    res = {"flights": len(flights_), "groups": {}}
    fa = [bool((run_monitor(f, rule, ranks)[0] & f.normal).any()) for f in flights_ if f.lock is not None]
    res["false_alarm"] = fm._rate(sum(fa), len(fa))
    for g in GROUPS:
        members = [f for f in flights_ if f.group == g]
        det = det5 = 0
        delays, decl, pick_hits = [], {}, 0
        for f in members:
            alarm, pu, types, tau = run_monitor(f, rule, ranks)
            lo, hi = f.win
            hits = np.flatnonzero(alarm[lo:hi])
            if pick_hits is not None and pu is not None and pu >= tau:
                pick_hits += 1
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
                            "declared": dict(sorted(decl.items())), "type_accuracy": fm._rate(right, sum(decl.values()))}
        if g == "first_pick":
            res["groups"][g]["pick_check"] = fm._rate(pick_hits, len(members))
    rp = [f for f in flights_ if f.right_pick and f.lock is not None and f.pick_raw is not None]
    false_flags = 0
    for f in rp:
        _, pu, _, tau = run_monitor(f, rule, ranks)
        false_flags += pu is not None and pu >= tau
    res["right_pick_flagged"] = fm._rate(false_flags, len(rp))
    return res


def load_fit(colour_rule, pick_rows):
    out = []
    for r in mo.load(list(mo.FIT_RUNS), colour_rule, pick_rows):
        result = json.loads((mo.EVAL / f"{r['run']}.json").read_text(encoding="utf-8"))
        by_id, _ = sources(result)
        row = next(x for t, lang, x in flights(result) if t == r["trial"] and lang == r["lang"])
        raw = dict(r["pick_raw"]) if r["pick_raw"] else None
        if raw is not None and row.get("pick"):
            extra = v2_pick_from_render(r["run"], f"{r['trial']}_{r['lang']}", row["pick"],
                                        sentence_family(by_id[r["trial"]]["sentence"]["en"]), colour_rule)
            raw.update(extra if extra is not None else {"pick_g1c": np.nan, "pick_g2c_zero": 0.0})
        out.append(Flight(r["run"], r["trial"], r["lang"], r["labels"], r["sig"], raw, r["box_present"],
                          r["right_pick"]))
    return out


def ranks_of(rule):
    ranks = {n: mon.Rank([]) for n in list(mon.ALL_SIGNALS) + list(mon.PICK) + list(v2.PICK_V2)}
    ranks.update({n: mon.Rank(quantiles=q) for n, q in rule["ranks"].items()})
    return ranks


def dev_tau(flights_, rule, ranks, share=mo.DEV_FA):
    """The lowest tau with at most `share` of the fit flights alarming in their normal stretch (monitor_offline's
    dev threshold: per flight, the max over the normal stretch of the score and of the pick u at the lock)."""
    tick_chosen = [c for c in rule["chosen"] if c in mon.ALL_SIGNALS]
    pick_chosen = [c for c in rule["chosen"] if c in mon.PICK or c in v2.PICK_V2]
    fs = []
    for f in flights_:
        if f.lock is None:
            continue
        _, total = mon.layer_scores(f.sig, ranks, tick_chosen)
        v = float(total[f.normal].max()) if f.normal.any() else -np.inf
        if f.pick_raw is not None and f.lock < len(f.normal) and f.normal[f.lock]:
            v = max(v, mon.pick_score(f.pick_raw, ranks, pick_chosen, rule["pick_map"]))
        fs.append(v)
    for tau in [-np.inf] + [np.nextafter(v, np.inf) for v in sorted({v for v in fs if v > -np.inf})]:
        if np.mean([v >= tau for v in fs]) <= share:
            return float(tau), float(np.mean([v >= tau for v in fs]))
    return float("inf"), 0.0


def cmd_fit():
    if RULE_V2.exists():
        raise SystemExit(f"{RULE_V2.relative_to(ROOT)} exists: v2 is frozen once")
    v1 = json.loads(mo.RULE.read_text(encoding="utf-8"))
    colour_rule = v1["colour_rule"]
    fit = load_fit(colour_rule, mo.pick_table(["pick_check", "pick_check_checkset"]))
    vals = [f.pick_raw["pick_g1c"] for f in fit if f.pick_raw and f.right_pick and np.isfinite(f.pick_raw["pick_g1c"])]
    rule = {"version": 2, "chosen": [("pick_g1c" if c == "pick_g1" else c) for c in v1["chosen"]], "k": v1["k"],
            "pick_map": v1["pick_map"], "colour_rule": colour_rule, "compat": v2.COMPAT, "defer_s": v2.DEFER_S,
            "loss_share": v2.LOSS_SHARE, "fit_runs": list(mo.FIT_RUNS),
            "ranks": {**{n: v1["ranks"][n] for n in v1["chosen"] if n in mon.ALL_SIGNALS},
                      "pick_g1c": mon.Rank(vals).q.tolist(), "vlm_low_conf": v1["ranks"].get("vlm_low_conf", [])}}
    ranks = ranks_of(rule)
    rule["dev_tau"], rule["dev_false_alarm_share"] = dev_tau(fit, rule, ranks)
    v1_res, v2_res = evaluate(fit, v1, ranks_of(v1)), evaluate(fit, rule, ranks)
    rule["fit"] = v2_res
    rule["fit_v1_same_code"] = v1_res
    rule["code_sha256"] = {p: sha(p) for p in CODE}
    rule["note"] = ("v2 = v1 with the pick check on compatible colour families (gray sentence: gray, white or black "
                    "box; white sentence: white or gray) and the failure type confirmed 2 s after the alarm by the "
                    "box's presence; decided on the open fit flights before any new flight was flown")
    rule["check_runs_log"] = []
    RULE_V2.write_text(json.dumps(rule, indent=1, default=float), encoding="utf-8")
    show("fit, v1", v1_res)
    show("fit, v2", v2_res)
    print(f"v2 dev tau {rule['dev_tau']:.6f} (v1 {v1['dev_tau']:.6f}); wrote {RULE_V2.relative_to(ROOT)}")


def show(label, r):
    print(f"{label}: {r['flights']} flights, false alarm {r['false_alarm']['k']}/{r['false_alarm']['n']}, "
          f"right picks flagged {r['right_pick_flagged']['k']}/{r['right_pick_flagged']['n']}")
    for g, v in r["groups"].items():
        print(f"  {g:10} detected {v['rate']['k']}/{v['rate']['n']} (5 s {v['within_5s']['k']}), "
              f"delay {v['delay_s_median']} s, types {v['declared']} -> accuracy "
              f"{v['type_accuracy']['k']}/{v['type_accuracy']['n']}"
              + (f", pick check {v['pick_check']['k']}/{v['pick_check']['n']}" if "pick_check" in v else ""))


def load_runs(runs):
    out = []
    for run in runs:
        result = json.loads((mo.EVAL / f"{run}.json").read_text(encoding="utf-8"))
        refuse_sealed(run, result)
        labs = {(f["trial"], f["language"]): f
                for f in json.loads((mo.LABELS / f"{run}.json").read_text(encoding="utf-8"))["flights"]}
        for tid, lang, row in flights(result):
            ev = dict(np.load(mo.EVAL / run / f"{tid}_{lang}.npz"))
            lab = labs[(tid, lang)]
            sig = signals.flight_signals(ev, lab["lock_tick"])
            pick = json.loads(str(ev["sh_pick"]))["raw"] if "sh_pick" in ev else None
            p = row.get("pick")
            out.append(Flight(run, tid, lang, lab, sig, pick, np.isfinite(ev["box"]).all(1),
                              bool(p and p["right"] and p.get("track_started", True))))
    return out


def cmd_check(runs):
    rule = json.loads(RULE_V2.read_text(encoding="utf-8"))
    bad = [p for p, h in rule["code_sha256"].items() if sha(p) != h]
    if bad:
        raise SystemExit(f"code changed since the freeze: {bad}")
    v1 = json.loads(mo.RULE.read_text(encoding="utf-8"))
    fl = load_runs(runs)
    r1, r2 = evaluate(fl, v1, ranks_of(v1)), evaluate(fl, rule, ranks_of(rule))
    show(f"check {runs}, v1", r1)
    show(f"check {runs}, v2", r2)
    rule["check_runs_log"].append({"runs": runs, "v1": r1, "v2": r2})
    RULE_V2.write_text(json.dumps(rule, indent=1, default=float), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["fit", "check"])
    p.add_argument("--runs", nargs="*", default=[])
    args = p.parse_args()
    if args.what == "fit":
        return cmd_fit()
    return cmd_check(args.runs)


if __name__ == "__main__":
    main()
