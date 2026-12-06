"""Evaluation of unified type-specific failure recovery (ReacquireV2 + SwitchRecover + Redesignate).

Evaluates causal, zero-ground-truth recovery in CARLA on:
  - overpass_dev  : open A3 overpass trials (fdev-A3-001..010, gen-A3-01..06), same set as demo_search_check.py
  - silent_dev    : open dev A2 trials with observed silent switches (fdev-A2-010,014,033,039; fdevx-A2-...)
  - freeze        : freezes parameters, code SHA256 hashes, dev results and adoption rules into
                    outputs/failure_map/recovery_rule.json before unseen check trials are run
  - check_overpass: runs once on newly generated unseen open A3 trials (open5_a3)
  - check_silent  : runs once on newly generated unseen open A2 trials (open5_a2)

Run from car_follow/:
    uv run python scripts/recovery_eval.py overpass_dev [--limit N] [--langs en]
    uv run python scripts/recovery_eval.py silent_dev [--limit N] [--langs en]
    uv run python scripts/recovery_eval.py freeze
    uv run python scripts/recovery_eval.py check_overpass
    uv run python scripts/recovery_eval.py check_silent
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import carla
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import demo_app as app  # noqa: E402
from scripts.demo1_eval import FAILURE_OUT, fly_trial  # noqa: E402
from scripts.demo1_follow import DT, XODR  # noqa: E402
from src.car_follow import command, first_pick, recovery, shadow_v3  # noqa: E402

RULE = ROOT / "outputs" / "failure_map" / "recovery_rule.json"
OUT = ROOT / "outputs" / "failure_map"
CODE = (
    "src/car_follow/reacquire_v2.py",
    "src/car_follow/switch_recover.py",
    "src/car_follow/recovery.py",
    "scripts/recovery_eval.py",
)

OVERPASS_DEV = (
    [{"id": f"fdev-A3-{i:03d}", "run": "lists/dev"} for i in range(1, 11)]
    + [{"id": f"gen-A3-{i:02d}", "run": "open2_mix"} for i in range(1, 7)]
)
SILENT_DEV = (
    [{"id": t, "run": "lists/dev"} for t in ("fdev-A2-010", "fdev-A2-014", "fdev-A2-033", "fdev-A2-039")]
    + [{"id": f"fdevx-A2-{i:03d}", "run": "lists/dev_extra"} for i in (12, 25, 35, 39, 42, 53)]
)


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def load_wmap():
    if XODR.exists():
        return carla.Map("Town05_Opt", XODR.read_text(encoding="utf-8"))
    return None


def score_events(ev, coord):
    """Score reacquire, switch recovery and redesignate outcomes purely post-hoc from simulator owner."""
    own_all = ev["owner"]
    res = {"reacquire": [], "switch": [], "redesignate": None}
    if coord.reacquire is not None:
        for k, st in coord.reacquire.events:
            row = {"t_s": round(k * DT, 2), "state": st}
            if st == "found":
                win = own_all[k + 1:k + 1 + int(2.0 / DT)]
                win = win[win >= 0]
                rest = own_all[k + 1:]
                rest = rest[rest >= 0]
                row["target_in_box_share"] = round(float(np.mean(win == 0)), 3) if len(win) else None
                row["reacquired_target"] = bool(len(win) and np.mean(win == 0) >= 0.8)
                row["rest_target_share"] = round(float(np.mean(rest == 0)), 3) if len(rest) else None
            res["reacquire"].append(row)
    if coord.switch_rec is not None:
        for e in coord.switch_rec.events:
            row = {"t_s": round(e.tick * DT, 2), "mode": e.mode, "outcome": e.outcome,
                   "candidates": e.candidates, "hist_dist": e.hist_dist, "vlm_log_ratio": e.vlm_log_ratio}
            if e.outcome == "relocked" and e.lock_tick is not None:
                k = e.lock_tick
                win = own_all[k + 1:k + 1 + int(2.0 / DT)]
                win = win[win >= 0]
                rest = own_all[k + 1:]
                rest = rest[rest >= 0]
                row["target_in_box_share"] = round(float(np.mean(win == 0)), 3) if len(win) else None
                row["reacquired_target"] = bool(len(win) and np.mean(win == 0) >= 0.8)
                row["rest_target_share"] = round(float(np.mean(rest == 0)), 3) if len(rest) else None
            res["switch"].append(row)
    if coord.redesignate is not None and coord.redesignate.attempt is not None:
        res["redesignate"] = app.Engine.redesignate_result(coord.redesignate, ev)
    # Whole-flight target share after lock
    lock = int(np.flatnonzero(ev["track_id"] >= 0)[0]) if (ev["track_id"] >= 0).any() else 0
    post = own_all[lock:]
    res["target_hold_all"] = round(float(np.mean(post == 0)), 3) if len(post) else 0.0
    res["wrong_car_ticks"] = int(np.sum(post > 0))
    return res


def run_flights(eng, wmap, trial_set, langs, out_path, mode_flags, video_dir=None):
    shadow_v3.install_row_hits()
    out = {"set": [s["id"] for s in trial_set], "langs": langs, "flags": mode_flags, "flights": []}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for s in trial_set:
        sc = dict(s, title=s["id"], seen="")
        trial, rec = app.load_scenario(sc)
        for lang in langs:
            cmd = command.parse(trial["sentence"][lang])
            t0 = time.time()
            request = first_pick.Request(eng.picker, cmd.sentence, first_pick.seed_for(trial["id"], cmd.language),
                                         eng.threshold, prompt="v2")
            sh = recovery.RecoveryShadow(eng.rule, len(rec["pos"]), cmd.family, eng.v3_params, act=True)
            coord = recovery.RecoveryCoordinator(
                sh, cmd.family, eng.rule["colour_rule"], DT, wmap=wmap, vlm_model=eng.picker,
                sentence=cmd.sentence, seed=first_pick.seed_for(trial["id"], cmd.language),
                threshold=eng.threshold, **mode_flags)
            vid = None if video_dir is None else str(Path(video_dir) / f"{s['id']}_{lang}.mp4")
            ev, log, wall = fly_trial(eng.client, eng.world, trial, rec, 3, "on",
                                      eng.raster if vid else None, vid, False, eng.det,
                                      request=request, shadow=sh, responder=coord)
            sh.finish()
            sc_res = score_events(ev, coord)
            re_ev = sc_res["reacquire"]
            sw_ev = sc_res["switch"]
            row = {
                "trial": s["id"], "run": s["run"], "language": lang, "sentence": cmd.sentence,
                "first_pick_right": (request.record or {}).get("right"),
                "alarms": [(round(t * DT, 2), k) for t, k in sh.events],
                "searches": sum(e["state"] == "searching" for e in re_ev),
                "reacquired_target": sum(bool(e.get("reacquired_target")) for e in re_ev),
                "reacquire_other": sum(e["state"] == "found" and e.get("reacquired_target") is False for e in re_ev),
                "reacquire_failed": sum(e["state"] == "failed" for e in re_ev),
                "switch_attempts": len(sw_ev),
                "switch_relocked_target": sum(bool(e.get("reacquired_target")) for e in sw_ev),
                "switch_relocked_other": sum(e["outcome"] == "relocked" and e.get("reacquired_target") is False for e in sw_ev),
                "switch_identity_unknown": sum(e["outcome"] == "identity_unknown" for e in sw_ev),
                "target_hold_all": sc_res["target_hold_all"],
                "wrong_car_ticks": sc_res["wrong_car_ticks"],
                "reacquire_events": re_ev,
                "switch_events": sw_ev,
                "redesignate": sc_res["redesignate"],
                "wall_s": round(time.time() - t0, 1),
            }
            out["flights"].append(row)
            print(json.dumps({k: row[k] for k in (
                "trial", "language", "searches", "reacquired_target", "reacquire_other",
                "switch_attempts", "switch_relocked_target", "switch_relocked_other",
                "switch_identity_unknown", "target_hold_all", "wrong_car_ticks", "wall_s"
            )}), flush=True)
            out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")

    fl = out["flights"]
    out["summary"] = {
        "flights": len(fl),
        "with_search": sum(f["searches"] > 0 for f in fl),
        "reacquired_target_flights": sum(f["reacquired_target"] > 0 for f in fl),
        "reacquired_target_events": sum(f["reacquired_target"] for f in fl),
        "reacquire_other_events": sum(f["reacquire_other"] for f in fl),
        "reacquire_failed_events": sum(f["reacquire_failed"] for f in fl),
        "with_switch_recovery": sum(f["switch_attempts"] > 0 for f in fl),
        "switch_relocked_target_flights": sum(f["switch_relocked_target"] > 0 for f in fl),
        "switch_relocked_target_events": sum(f["switch_relocked_target"] for f in fl),
        "switch_relocked_other_events": sum(f["switch_relocked_other"] for f in fl),
        "switch_identity_unknown_events": sum(f["switch_identity_unknown"] for f in fl),
        "mean_target_hold": round(float(np.mean([f["target_hold_all"] for f in fl])), 4) if fl else 0.0,
        "total_wrong_car_s": round(sum(f["wrong_car_ticks"] for f in fl) * DT, 2),
    }
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("SUMMARY", json.dumps(out["summary"], ensure_ascii=False), flush=True)
    return out


def list_trials(run_name):
    trials = sorted(p.stem for p in (FAILURE_OUT / run_name / "trials").glob("*.json"))
    return [{"id": t, "run": run_name} for t in trials]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["overpass_dev", "silent_dev", "freeze", "check_overpass", "check_silent"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--langs", nargs="+", default=["en", "ko"])
    p.add_argument("--run", default=None, help="override trial run folder for check_overpass / check_silent")
    p.add_argument("--video-dir", default=None)
    args = p.parse_args()

    if args.what == "freeze":
        if RULE.exists():
            raise SystemExit(f"{RULE} exists: frozen once")
        ov = json.loads((OUT / "recovery_overpass_dev.json").read_text(encoding="utf-8"))
        sw = json.loads((OUT / "recovery_silent_dev.json").read_text(encoding="utf-8"))
        rule = {
            "date": time.strftime("%Y-%m-%d %H:%M"),
            "dev_overpass_summary": ov["summary"],
            "dev_silent_summary": sw["summary"],
            "adoption_rule": {
                "overpass": "ReacquireV2 recovers >= 50% of searched unseen overpass flights (vs 1/28 for v1)",
                "silent": "SwitchRecover recovers >= 50% of alarmed silent-switch attempts onto true target, with wrong-car relocks < target relocks",
            },
            "code_sha256": {k: sha(k) for k in CODE},
            "check_runs_log": [],
        }
        RULE.write_text(json.dumps(rule, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {RULE}")
        return

    wmap = load_wmap()
    flags = {"enable_redesignate": True, "enable_reacquire": True, "enable_switch_recover": True}
    with app.Engine(start=True, monitor="v3") as eng:
        if args.what == "overpass_dev":
            ts = OVERPASS_DEV[:args.limit]
            out_p = OUT / ("recovery_overpass_dev_pilot.json" if args.limit else "recovery_overpass_dev.json")
            run_flights(eng, wmap, ts, args.langs, out_p, flags, video_dir=args.video_dir)
        elif args.what == "silent_dev":
            ts = SILENT_DEV[:args.limit]
            out_p = OUT / ("recovery_silent_dev_pilot.json" if args.limit else "recovery_silent_dev.json")
            run_flights(eng, wmap, ts, args.langs, out_p, flags, video_dir=args.video_dir)
        elif args.what in ("check_overpass", "check_silent"):
            rule = json.loads(RULE.read_text(encoding="utf-8"))
            bad = [k for k, h in rule["code_sha256"].items() if sha(k) != h]
            if bad:
                raise SystemExit(f"code changed since freeze: {bad}")
            run_name = args.run or ("open5_a3" if args.what == "check_overpass" else "open5_a2")
            if any(x["what"] == args.what and x["run"] == run_name for x in rule["check_runs_log"]):
                raise SystemExit(f"{args.what} on {run_name} already ran once")
            ts = list_trials(run_name)[:args.limit]
            out_p = OUT / f"recovery_{args.what}_{run_name}.json"
            res = run_flights(eng, wmap, ts, args.langs, out_p, flags, video_dir=args.video_dir)
            rule["check_runs_log"].append({
                "what": args.what, "run": run_name, "date": time.strftime("%Y-%m-%d %H:%M"),
                "summary": res["summary"],
            })
            RULE.write_text(json.dumps(rule, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

