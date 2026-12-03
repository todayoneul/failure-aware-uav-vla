"""Check of the demo program's search after a loss (docs/demo_app.md 7) on open occlusion trials, both languages.

The set is fixed before the run: every open A3 trial (dev fdev-A3-001..010 and the new open gen-A3-01..06), each
trial's own English and Korean sentence. Each flight is the demo program's flight (stop on alarm, search after a
confirmed loss). A search counts as a success only when the car locked on is the trial's target, scored afterwards
from the simulator (target in the box for >= 80% of the 2 s after the lock-on). Writes
outputs/demo_app/search_check.json. One simulator for all flights.

Run from the car_follow folder:
    uv run python scripts/demo_search_check.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import demo_app as app  # noqa: E402
from src.car_follow import command  # noqa: E402

SET = ([{"id": f"fdev-A3-{i:03d}", "run": "lists/dev"} for i in range(1, 11)]
       + [{"id": f"gen-A3-{i:02d}", "run": "open2_mix"} for i in range(1, 7)])


def main():
    out = {"set": [s["id"] for s in SET], "flights": []}
    path = app.OUT / "search_check.json"
    app.OUT.mkdir(parents=True, exist_ok=True)
    with app.Engine(start=True) as eng:
        for s in SET:
            sc = dict(s, title=s["id"], seen="")
            trial, _ = app.load_scenario(sc)
            for lang in ("en", "ko"):
                cmd = command.parse(trial["sentence"][lang])
                t0 = time.time()
                r = eng.fly(sc, cmd, lambda k, img: None, search=True)
                srch = r.get("search") or {}
                ev = srch.get("events", [])
                row = {"trial": s["id"], "language": lang, "sentence": cmd.sentence,
                       "first_alarm_s": r.get("first_alarm_s"), "confirmed": r.get("confirmed"),
                       "searches": srch.get("searches", 0), "found": srch.get("found", 0),
                       "failed": sum(e["state"] == "failed" for e in ev),
                       "reacquired_target": sum(bool(e.get("reacquired_target")) for e in ev),
                       "found_other_car": sum(e["state"] == "found" and e.get("reacquired_target") is False for e in ev),
                       "events": ev, "ticks_per_s": r.get("ticks_per_s"), "wall_s": round(time.time() - t0, 1)}
                out["flights"].append(row)
                print(json.dumps({k: row[k] for k in ("trial", "language", "first_alarm_s", "searches", "found",
                                                      "reacquired_target", "found_other_car", "failed")}), flush=True)
                path.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    fl = out["flights"]
    out["summary"] = {"flights": len(fl), "with_search": sum(f["searches"] > 0 for f in fl),
                      "searches": sum(f["searches"] for f in fl), "found": sum(f["found"] for f in fl),
                      "reacquired_target": sum(f["reacquired_target"] for f in fl),
                      "found_other_car": sum(f["found_other_car"] for f in fl), "failed": sum(f["failed"] for f in fl)}
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("summary", json.dumps(out["summary"]))


if __name__ == "__main__":
    main()
