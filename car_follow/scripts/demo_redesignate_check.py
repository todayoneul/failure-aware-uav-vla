"""Check of the demo program's re-designation after a first-pick alarm (src/car_follow/redesignate.py,
docs/demo_app.md 8) on open trials, both languages. Each flight is the demo program's flight with the re-designation
on (monitor v3, stop on alarm); a flight with no first-pick alarm at the lock-on is ended there. Whether the car locked
on is the trial's target is scored afterwards from the simulator only (target in the box for >= 80% of the 2 s after
the lock-on). One simulator for all flights.

    dev     the open dev flights whose first pick raised the alarm (v2 at its calibrated threshold, replayed on their
            records): 18 wrong picks and 4 right ones in 11 trials. For developing; may be run more than once.
    freeze  write outputs/failure_map/redesignate_rule.json once: the parameters, the code hashes, the dev result,
            the check run's name, and the adoption rule, before the check trials are generated.
    check   every trial of the named check run, once (refused if the code changed since the freeze or it ran).

Run from the car_follow folder:
    uv run python scripts/demo_redesignate_check.py dev
    uv run python scripts/demo_redesignate_check.py freeze
    uv run python scripts/demo_redesignate_check.py check
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import demo_app as app  # noqa: E402
from scripts.demo1_eval import FAILURE_OUT  # noqa: E402
from src.car_follow import command, redesignate as rdm  # noqa: E402

DEV = ([{"id": t, "run": "lists/dev"} for t in ("fdev-A2-028", "fdev-A2-040", "fdev-A3-006")]
       + [{"id": f"fdevx-A2-{i:03d}", "run": "lists/dev_extra"} for i in (32, 37, 46, 52, 55)]
       + [{"id": f"gen-A2-{i:02d}", "run": "open2_a2"} for i in (13, 16, 25)])
CHECK_RUN = "open4_a2"
RULE = ROOT / "outputs" / "failure_map" / "redesignate_rule.json"
CODE = ("src/car_follow/redesignate.py", "scripts/demo_redesignate_check.py", "src/car_follow/shadow_v3.py")


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def check_set():
    trials = sorted(p.stem for p in (FAILURE_OUT / CHECK_RUN / "trials").glob("*.json"))
    return [{"id": t, "run": CHECK_RUN} for t in trials]


def fly_set(trial_set, path):
    out = {"set": [s["id"] for s in trial_set], "flights": []}
    path.parent.mkdir(parents=True, exist_ok=True)
    with app.Engine(start=True, monitor="v3") as eng:
        for s in trial_set:
            sc = dict(s, title=s["id"], seen="")
            trial, _ = app.load_scenario(sc)
            for lang in ("en", "ko"):
                cmd = command.parse(trial["sentence"][lang])
                t0 = time.time()
                r = eng.fly(sc, cmd, None, redesignate=True, stop_after_pick=True)
                rd = r.get("redesignate") or {}
                pick_alarm = any(kind == "first_pick" for _, kind in r["alarms"])
                row = {"trial": s["id"], "run": s["run"], "language": lang, "sentence": cmd.sentence,
                       "first_pick_right": r.get("first_pick_right"), "pick_alarm": pick_alarm,
                       "pick": r.get("pick"), "redesignate": rd or None, "outcome": outcome(r, rd, pick_alarm),
                       "alarms": r["alarms"], "aborted_after_pick": r["aborted"], "wall_s": round(time.time() - t0, 1)}
                out["flights"].append(row)
                print(json.dumps({k: row[k] for k in ("trial", "language", "first_pick_right", "pick_alarm",
                                                      "outcome")} | {"compatible": rd.get("compatible"),
                                                                     "share": rd.get("target_in_box_share"),
                                                                     "rest": rd.get("rest_target_share")}),
                      flush=True)
                path.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    out["summary"] = summarize(out["flights"])
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("summary", json.dumps(out["summary"], ensure_ascii=False))
    return out


def outcome(r, rd, pick_alarm):
    if not pick_alarm:
        return "no_pick_alarm"
    if not rd or rd.get("outcome") in (None, "picking"):
        return "not_tried"
    if rd["outcome"] != "locked":
        return "failed"           # no compatible car, or the chosen car was lost before it had a position
    if r["aborted"] or rd.get("reacquired_target") is None:
        return "unscored"
    return "target" if rd["reacquired_target"] else "other_car"


def summarize(flights):
    def count(rows):
        c = {}
        for f in rows:
            c[f["outcome"]] = c.get(f["outcome"], 0) + 1
        return c
    wrong = [f for f in flights if f["first_pick_right"] is False]
    right = [f for f in flights if f["first_pick_right"] is True]
    return {"flights": len(flights), "wrong_picks": len(wrong),
            "wrong_picks_alarmed": sum(f["pick_alarm"] for f in wrong),
            "right_picks_alarmed": sum(f["pick_alarm"] for f in right),
            "wrong_pick_outcomes": count([f for f in wrong if f["pick_alarm"]]),
            "right_pick_outcomes": count([f for f in right if f["pick_alarm"]])}


def cmd_freeze():
    if RULE.exists():
        raise SystemExit(f"{RULE.relative_to(ROOT)} exists: frozen once")
    dev = json.loads((app.OUT / "redesignate_dev.json").read_text(encoding="utf-8"))
    rule = {"params": {"colour_max": rdm.COLOUR_MAX, "seed_shift": rdm.SEED_SHIFT,
                       "delay_s": app.first_pick.PICK_DELAY_S, "monitor": "v3"},
            "dev": dev["summary"], "dev_set": dev["set"], "check_run": CHECK_RUN,
            "selection": ("Designed before any flight: the VLM chooses among the candidates of a compatible colour "
                          "(G1c < 0.5, the search's gate), one candidate is taken as it is, none leaves the drone "
                          "held. Dev (22 flights): the 18 alarmed wrong picks all ended on the target; of the 4 "
                          "alarmed right picks, 2 kept the target and 2 (fdev-A3-006, the target's colour misread "
                          "in the overpass shade) moved to another car. A gate at the frozen VLM ambiguity threshold "
                          "(log(p1/p2) 8.173) was looked at and not used: it would stop both moves but also 10 of "
                          "the 18 recoveries (re-pick log ratios 0.76-7.78), and a lower value would be fitted to "
                          "one trial. No parameter was changed after the dev flights."),
            "check_generation": "make_failure_trials.py pilot --conditions A2 --count 40 --seed-offset 7600 "
                                "--name open4_a2 (generated after this file is written)",
            "adoption_rule": ("Written before the check trials exist. On the check flights whose first pick raised "
                              "the alarm: (1) re-designation locks on to the trial's target in at least half of the "
                              "alarmed wrong picks, and (2) it moves fewer flights from the target to another car "
                              "(alarmed right picks ending on another car) than it moves onto the target. Both: the "
                              "demo program re-designates after a first-pick alarm by default; otherwise it only "
                              "stops, and the result is recorded as it is."),
            "code_sha256": {p: sha(p) for p in CODE}, "check_runs_log": []}
    RULE.write_text(json.dumps(rule, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {RULE.relative_to(ROOT)}")


def cmd_check():
    rule = json.loads(RULE.read_text(encoding="utf-8"))
    bad = [p for p, h in rule["code_sha256"].items() if sha(p) != h]
    if bad:
        raise SystemExit(f"code changed since the freeze: {bad}")
    if rule["check_runs_log"]:
        raise SystemExit("the check was run already (once)")
    out = fly_set(check_set(), app.OUT / f"redesignate_{CHECK_RUN}.json")
    s = out["summary"]
    w, r = s["wrong_pick_outcomes"], s["right_pick_outcomes"]
    alarmed_wrong = s["wrong_picks_alarmed"]
    ok1 = alarmed_wrong > 0 and w.get("target", 0) >= alarmed_wrong / 2
    ok2 = r.get("other_car", 0) < w.get("target", 0)
    rule["check_runs_log"].append({"run": CHECK_RUN, "date": time.strftime("%Y-%m-%d %H:%M"), "summary": s})
    rule["adoption"] = {"target_at_least_half": ok1, "harm_less_than_gain": ok2,
                        "decision": "adopted" if ok1 and ok2 else "not_adopted"}
    RULE.write_text(json.dumps(rule, indent=1, ensure_ascii=False), encoding="utf-8")
    print("adoption", json.dumps(rule["adoption"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["dev", "freeze", "check"])
    args = p.parse_args()
    if args.what == "dev":
        fly_set(DEV, app.OUT / "redesignate_dev.json")
    elif args.what == "freeze":
        cmd_freeze()
    else:
        cmd_check()


if __name__ == "__main__":
    main()
