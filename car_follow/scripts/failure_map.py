"""Stage 4 failure map (docs/monitor_plan.md 3). From the flight records and labels of open runs only: nothing is
flown again, and runs on a sealed list are refused (scripts/flight_signals.refuse_sealed), with no option to open them.

    rule   write outputs/failure_map/map_rule.json: the H1 decision rule (monitor_plan 3.2), the fit runs and the
           sha256 of the code and inputs. Written once, before any H1 number is computed; it refuses to overwrite.
    h1     the blind spot of each self-confidence signal (S1 detection score, S2 association cost) at its dev
           threshold, the one-sided Fisher test silent > loss, the trial-level permutation test, AUROC with a trial
           bootstrap, and S3 (the VLM's log(p1/p2)) on the first picks. Refuses to run if the code or inputs differ
           from the rule. Writes outputs/failure_map/h1.json and prints the tables.

The per-tick signals come from scripts/flight_signals.py (outputs/failure_map/signals/<run>/).

Run from the car_follow folder:
    uv run python scripts/failure_map.py rule
    uv run python scripts/failure_map.py h1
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
from scripts.failure_labels import flights  # noqa: E402
from scripts.flight_signals import refuse_sealed  # noqa: E402
from src.car_follow import calibrate, failure_metrics as fm  # noqa: E402
from src.car_follow.labels import DT  # noqa: E402

EVAL = ROOT / "outputs" / "demo1_eval"
LABELS = ROOT / "outputs" / "failure_labels"
OUT = ROOT / "outputs" / "failure_map"
SIGNALS = OUT / "signals"
RULE = OUT / "map_rule.json"

FIT_RUNS = ("config3_fdev", "config3_fdevx")
CODE = ("src/car_follow/signals.py", "src/car_follow/failure_metrics.py", "src/car_follow/calibrate.py",
        "src/car_follow/labels.py", "scripts/flight_signals.py", "scripts/failure_map.py")

H1_RULE = {
    "signals": {"S1": "score_low", "S2": "assoc_cost"},
    "alarm": "signal >= tau for k ticks in a row (calibrate.alarm_from_score); NaN counts as below",
    "k": 1,
    "k_sensitivity": [10],
    "dev_threshold": "per signal, the smallest tau at which at most 10% of the fit flights with a lock alarm somewhere "
                     "in their normal stretch (failure_metrics.normal_mask, near-miss windows left out)",
    "dev_false_alarm": 0.10,
    "detection_window": "failure_metrics.flight_metrics: from t_fail - 3 s (not before the lock) to the recovery, "
                        "else the flight's end",
    "late_caps_s": [2.0, 5.0],
    "blind_spot": "share of a group's flights with no alarm in the detection window",
    "groups": {"silent": list(fm.FAILURE_GROUPS["silent"]), "loss": list(fm.FAILURE_GROUPS["loss"])},
    "test": "one-sided Fisher exact test, flight level: blind-spot rate silent > loss, per signal",
    "alpha": 0.05,
    "bonferroni": 2,
    "verdict": "H1 supported if both S1 and S2 are significant at 0.05 / 2; partly supported if one is; "
               "not supported if neither",
    "permutation": "trial level, reported beside the Fisher test (not the verdict): clusters are (trial, group); "
                   "statistic silent blind share - loss blind share over flights; 10000 permutations of the cluster "
                   "groups, seed 0, p = (1 + count >= observed) / (1 + 10000)",
    "auroc": "tick level, per group: the ticks from t_fail - 3 s (not before the lock) to t_fail + 2 s of the group's "
             "flights against the normal-stretch ticks of all fit flights (NaN lowest); 95% interval from 1000 "
             "bootstrap resamples of trials, seed 0",
    "S3": {"signal": "vlm_low_conf", "clear_if_log_ratio_at_least": 8.173,
           "report": "share of the wrong first picks whose signal is 'clear', split into the target among the "
                     "candidates (colour-blind) and not among them, with Clopper-Pearson 95%; and the share of right "
                     "picks flagged ambiguous"},
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inputs():
    files = {}
    for run in FIT_RUNS:
        files[f"outputs/demo1_eval/{run}.json"] = sha256(EVAL / f"{run}.json")
        files[f"outputs/failure_labels/{run}.json"] = sha256(LABELS / f"{run}.json")
        h = hashlib.sha256()
        for f in sorted((SIGNALS / run).glob("*.npz")):
            h.update(f.name.encode())
            h.update(f.read_bytes())
        files[f"outputs/failure_map/signals/{run}/*.npz"] = h.hexdigest()
    return files


def write_rule():
    if RULE.exists():
        raise SystemExit(f"{RULE.relative_to(ROOT)} exists: the rule is fixed once")
    for run in FIT_RUNS:
        refuse_sealed(run, json.loads((EVAL / f"{run}.json").read_text(encoding="utf-8")))
    rule = {"written": "before any H1 number was computed", "fit_runs": list(FIT_RUNS), "h1": H1_RULE,
            "code_sha256": {c: sha256(ROOT / c) for c in CODE}, "inputs_sha256": inputs()}
    OUT.mkdir(parents=True, exist_ok=True)
    RULE.write_text(json.dumps(rule, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {RULE.relative_to(ROOT)}")


def check_rule():
    if not RULE.exists():
        raise SystemExit("no map_rule.json: run 'rule' first")
    rule = json.loads(RULE.read_text(encoding="utf-8"))
    bad = [c for c in CODE if rule["code_sha256"].get(c) != sha256(ROOT / c)]
    bad += [k for k, v in inputs().items() if rule["inputs_sha256"].get(k) != v]
    if bad or rule["h1"] != json.loads(json.dumps(H1_RULE)):
        raise SystemExit(f"code or inputs differ from the fixed rule: {bad or 'the H1 rule text'}")
    return rule


# ---------------------------------------------------------------- statistics

def fisher_greater(a, b, c, d):
    """One-sided Fisher exact p for the 2 x 2 table [[a, b], [c, d]] (rows: groups; columns: blind, seen), testing
    that row 1's blind share is greater: P(X >= a) under the hypergeometric with the margins fixed."""
    n1, n2, k = a + b, c + d, a + c
    total = math.comb(n1 + n2, k)
    return float(sum(math.comb(n1, x) * math.comb(n2, k - x) for x in range(a, min(n1, k) + 1)) / total)


def auroc(pos, neg):
    """Mann-Whitney AUROC with ties counted half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    allv = np.where(np.isnan(allv), -np.inf, allv)
    _, inverse, counts = np.unique(allv, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    mid = ends - (counts - 1) / 2.0   # average 1-based rank of each tied value
    rp = mid[inverse[:len(pos)]].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def rate(k, n):
    lo, hi = fm.clopper_pearson(k, n) if n else (None, None)
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4) if n else None,
            "ci95": [round(lo, 4), round(hi, 4)] if n else None}


# ---------------------------------------------------------------- data

def load_fit():
    """[{trial, lang, labels, sig (dict of arrays), pick}] over the fit runs."""
    rows = []
    for run in FIT_RUNS:
        result = json.loads((EVAL / f"{run}.json").read_text(encoding="utf-8"))
        refuse_sealed(run, result)
        labs = {(f["trial"], f["language"]): f
                for f in json.loads((LABELS / f"{run}.json").read_text(encoding="utf-8"))["flights"]}
        for tid, lang, row in flights(result):
            stem = tid if lang is None else f"{tid}_{lang}"
            z = np.load(SIGNALS / run / f"{stem}.npz")
            lab = labs[(tid, lang)]
            sig = {k: z[k] for k in z.files if k != "lock_tick" and z[k].ndim == 1}
            for v in sig.values():
                assert len(v) == lab["ticks"], (run, stem)
            rows.append({"run": run, "trial": tid, "lang": lang, "labels": lab, "sig": sig,
                         "pick": row.get("pick"), "vlm_low_conf": float(z["vlm_low_conf"])})
    return rows


def dev_threshold(rows, name, k, share):
    scores = [calibrate.flight_score(r["sig"][name], fm.normal_mask(r["labels"]), k)
              for r in rows if r["labels"]["lock_tick"] is not None]
    values = sorted({s for s in scores if s > -math.inf})
    for tau in [-math.inf] + [math.nextafter(v, math.inf) for v in values]:
        fa = np.mean([s >= tau for s in scores])
        if fa <= share:
            return tau, float(fa), len(scores)
    return math.inf, 0.0, len(scores)


def detected_within(lab, alarm, cap_s):
    t = lab["t_fail_tick"]
    lo = max(0, t - fm._ticks(fm.L_S))
    if lab["lock_tick"] is not None and lab["failure"] != "first_pick":
        lo = max(lo, lab["lock_tick"])
    hi = len(alarm) if lab["recovered_tick"] is None else lab["recovered_tick"]
    hi = min(hi, t + fm._ticks(cap_s) + 1)
    return fm.first_true(alarm, lo, hi) is not None


def window_ticks(lab, n):
    t = lab["t_fail_tick"]
    lo = max(0, t - fm._ticks(fm.L_S))
    if lab["lock_tick"] is not None:
        lo = max(lo, lab["lock_tick"])
    return np.arange(lo, min(n, t + fm._ticks(2.0) + 1))


def blind_table(rows, name, tau, k, rng):
    per_group = {}
    detail = []
    for r in rows:
        lab = r["labels"]
        g = fm.group_of(lab["failure"]) if lab["failure"] else None
        if g is None:
            continue
        alarm = calibrate.alarm_from_score(r["sig"][name], tau, k)
        m = fm.flight_metrics(lab, alarm)
        caps = {f"within_{c:g}s": detected_within(lab, alarm, c) for c in H1_RULE["late_caps_s"]}
        detail.append({"trial": r["trial"], "lang": r["lang"], "group": g, "failure": lab["failure"],
                       "detected": bool(m["detected"]), "delay_s": m["delay_s"], **caps})
    for g in ("silent", "loss", "first_pick"):
        d = [x for x in detail if x["group"] == g]
        per_group[g] = {"flights": len(d), "blind": rate(sum(not x["detected"] for x in d), len(d))}
        for c in H1_RULE["late_caps_s"]:
            per_group[g][f"blind_within_{c:g}s"] = rate(sum(not x[f"within_{c:g}s"] for x in d), len(d))
        delays = [x["delay_s"] for x in d if x["delay_s"] is not None]
        per_group[g]["delay_s_median"] = round(float(np.median(delays)), 2) if delays else None
    s, lo_ = per_group["silent"]["blind"], per_group["loss"]["blind"]
    a, b = s["k"], s["n"] - s["k"]
    c, d = lo_["k"], lo_["n"] - lo_["k"]
    p = fisher_greater(a, b, c, d)
    # trial-level permutation
    clusters = {}
    for x in detail:
        if x["group"] in ("silent", "loss"):
            cl = clusters.setdefault((x["trial"], x["group"]), [0, 0])
            cl[0] += not x["detected"]
            cl[1] += 1
    keys = list(clusters)
    blind = np.array([clusters[q][0] for q in keys], float)
    n = np.array([clusters[q][1] for q in keys], float)
    is_silent = np.array([q[1] == "silent" for q in keys])

    def stat(mask):
        return blind[mask].sum() / n[mask].sum() - blind[~mask].sum() / n[~mask].sum()

    obs = stat(is_silent)
    perm = np.random.default_rng(0)
    count = sum(stat(perm.permutation(is_silent)) >= obs - 1e-12 for _ in range(10000))
    return per_group, detail, {"fisher_p_one_sided": round(p, 6), "table": [[a, b], [c, d]],
                               "permutation_p": round((1 + count) / 10001, 5), "trial_clusters": len(keys),
                               "statistic": round(float(obs), 4)}


def auroc_table(rows, name, rng):
    neg_by_trial, pos_by_trial = {}, {g: {} for g in ("silent", "loss", "first_pick")}
    for r in rows:
        lab, v = r["labels"], r["sig"][name]
        if lab["lock_tick"] is not None:
            neg_by_trial.setdefault(r["trial"], []).append(v[fm.normal_mask(lab)])
        g = fm.group_of(lab["failure"]) if lab["failure"] else None
        if g is not None:
            pos_by_trial[g].setdefault(r["trial"], []).append(v[window_ticks(lab, len(v))])
    out = {}
    trials = sorted(set(neg_by_trial) | {t for d in pos_by_trial.values() for t in d})
    for g, pos in pos_by_trial.items():
        if not pos:
            out[g] = None
            continue

        def cat(d, ts):
            parts = [a for t in ts for a in d.get(t, [])]
            return np.concatenate(parts) if parts else np.array([])

        est = auroc(cat(pos, trials), cat(neg_by_trial, trials))
        boot = []
        for _ in range(1000):
            ts = rng.choice(trials, size=len(trials), replace=True)
            p_, n_ = cat(pos, ts), cat(neg_by_trial, ts)
            if len(p_) and len(n_):
                boot.append(auroc(p_, n_))
        out[g] = {"auroc": round(est, 4), "ci95": [round(float(np.percentile(boot, 2.5)), 4),
                                                   round(float(np.percentile(boot, 97.5)), 4)],
                  "pos_ticks": int(len(cat(pos, trials))), "flights": sum(len(v) for v in pos.values())}
    return out


def s3_table(rows):
    thr = H1_RULE["S3"]["clear_if_log_ratio_at_least"]
    groups = {"wrong_target_candidate": [], "wrong_target_not_candidate": [], "right": []}
    for r in rows:
        p = r["pick"]
        if not p:
            continue
        right = bool(p["right"] and p.get("track_started", True))
        clear = p.get("log_ratio") is not None and p.get("candidates", 0) >= 2 and p["log_ratio"] >= thr
        key = "right" if right else ("wrong_target_candidate" if p.get("target_is_candidate") else
                                     "wrong_target_not_candidate")
        groups[key].append({"trial": r["trial"], "lang": r["lang"], "signal": p.get("signal"), "clear": bool(clear),
                            "log_ratio": p.get("log_ratio"), "candidates": p.get("candidates")})
    out = {}
    for k, v in groups.items():
        out[k] = {"picks": len(v), "clear": rate(sum(x["clear"] for x in v), len(v)),
                  "flagged": rate(sum(not x["clear"] for x in v), len(v)),
                  "signal_counts": {s: sum(x["signal"] == s for x in v) for s in sorted({x["signal"] for x in v})}}
    out["wrong_target_candidate"]["picks_list"] = groups["wrong_target_candidate"]
    out["wrong_target_not_candidate"]["picks_list"] = groups["wrong_target_not_candidate"]
    return out


def h1():
    rule = check_rule()
    rows = load_fit()
    rng = np.random.default_rng(0)
    alpha = H1_RULE["alpha"] / H1_RULE["bonferroni"]
    result = {"rule": str(RULE.relative_to(ROOT)), "flights": len(rows), "signals": {}}
    sig_ok = {}
    for sid, name in H1_RULE["signals"].items():
        entry = {}
        for k in [H1_RULE["k"]] + H1_RULE["k_sensitivity"]:
            tau, fa, n = dev_threshold(rows, name, k, H1_RULE["dev_false_alarm"])
            per_group, detail, test = blind_table(rows, name, tau, k, rng)
            entry[f"k{k}"] = {"tau": tau, "fit_false_alarm": round(fa, 4), "flights_with_lock": n,
                              "groups": per_group, "test": test, "significant": test["fisher_p_one_sided"] < alpha,
                              "silent_flights": [x for x in detail if x["group"] == "silent"]}
        entry["auroc"] = auroc_table(rows, name, rng)
        result["signals"][sid] = entry
        sig_ok[sid] = entry[f"k{H1_RULE['k']}"]["significant"]
    n_sig = sum(sig_ok.values())
    result["verdict"] = {2: "supported", 1: "partly supported", 0: "not supported"}[n_sig]
    result["significant"] = sig_ok
    result["S3"] = s3_table(rows)
    (OUT / "h1.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"H1 on {len(rows)} fit flights ({', '.join(FIT_RUNS)}), rule {rule['written']}")
    for sid, entry in result["signals"].items():
        for kk in [f"k{H1_RULE['k']}"] + [f"k{k}" for k in H1_RULE["k_sensitivity"]]:
            e = entry[kk]
            print(f"  {sid} {H1_RULE['signals'][sid]} {kk}: tau {e['tau']:.4f}, fit false alarm {e['fit_false_alarm']}"
                  f" of {e['flights_with_lock']} flights")
            for g, v in e["groups"].items():
                b = v["blind"]
                print(f"     {g:10} blind {b['k']:3}/{b['n']:3} = {b['rate']}  ci {b['ci95']}  "
                      f"(within 2 s {v['blind_within_2s']['k']}, within 5 s {v['blind_within_5s']['k']}), "
                      f"delay median {v['delay_s_median']}")
            t = e["test"]
            print(f"     Fisher one-sided p {t['fisher_p_one_sided']} (alpha {alpha}), permutation p "
                  f"{t['permutation_p']} over {t['trial_clusters']} trial clusters -> "
                  f"{'significant' if e['significant'] else 'not significant'}")
        for g, v in entry["auroc"].items():
            if v:
                print(f"     AUROC {g:10} {v['auroc']} ci {v['ci95']} ({v['flights']} flights)")
    for k, v in result["S3"].items():
        print(f"  S3 {k}: {v['picks']} picks, clear {v['clear']['k']} ({v['clear']['rate']}, ci {v['clear']['ci95']})")
    print(f"  verdict: H1 {result['verdict']}")
    print(f"  wrote {(OUT / 'h1.json').relative_to(ROOT)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["rule", "h1"])
    args = p.parse_args()
    write_rule() if args.what == "rule" else h1()


if __name__ == "__main__":
    main()
