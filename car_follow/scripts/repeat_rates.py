"""Stage 4 (docs/monitor_plan.md 3.1 and 9, decision 5): how often the same trial fails when flown again. The 14 open
trials with a silent switch or drift in dev and dev_extra were flown twice more in both languages
(config3_frep1_*, config3_frep2_*); with the first flight that is 6 flights per trial. Reported apart from the fit
flights' map. No simulator.

Run from the car_follow folder:
    uv run python scripts/repeat_rates.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.car_follow import failure_metrics as fm  # noqa: E402

LABELS = ROOT / "outputs" / "failure_labels"
FIRST = {"fdev": "config3_fdev", "fdevx": "config3_fdevx"}
REPEATS = {"fdev": ["config3_frep1_fdev", "config3_frep2_fdev"], "fdevx": ["config3_frep1_fdevx", "config3_frep2_fdevx"]}


def load(run):
    return {(f["trial"], f["language"]): f for f in json.loads((LABELS / f"{run}.json").read_text(encoding="utf-8"))
            ["flights"]}


def main():
    rows = {}
    for part in ("fdev", "fdevx"):
        first = load(FIRST[part])
        reps = [load(r) for r in REPEATS[part]]
        trials = sorted({t for t, _ in reps[0]})
        for tid in trials:
            outcomes = []
            for i, src in enumerate([first] + reps):
                for lang in ("en", "ko"):
                    f = src.get((tid, lang))
                    if f is not None:
                        outcomes.append({"round": i, "lang": lang, "failure": f["failure"],
                                         "group": fm.group_of(f["failure"]) if f["failure"] else None,
                                         "t_fail_s": f["t_fail_s"]})
            rows[tid] = outcomes
    total_silent = total = 0
    print("trial          flights  silent  loss  none   (round:lang:first label)")
    for tid, oc in rows.items():
        s = sum(o["group"] == "silent" for o in oc)
        lo = sum(o["group"] == "loss" for o in oc)
        no = sum(o["failure"] is None for o in oc)
        total_silent += s
        total += len(oc)
        seq = " ".join(f"{o['round']}{o['lang'][0]}:{(o['failure'] or '-')[:9]}" for o in oc)
        print(f"{tid:14} {len(oc):7} {s:7} {lo:5} {no:5}   {seq}")
    rep_only = [o for oc in rows.values() for o in oc if o["round"] > 0]
    rs = sum(o["group"] == "silent" for o in rep_only)
    r = fm._rate(rs, len(rep_only))
    print(f"silent in the repeats only: {rs}/{len(rep_only)} = {r['rate']} (ci {r['ci95']}); all flights {total_silent}/{total}")
    lang_agree = [len({o['group'] == 'silent' for o in oc if o['round'] == i}) == 1 for oc in rows.values()
                  for i in (1, 2)]
    print(f"repeat rounds where en and ko agree on a silent failure: {sum(lang_agree)}/{len(lang_agree)}")
    out = ROOT / "outputs" / "failure_map" / "repeat_rates.json"
    out.write_text(json.dumps({"trials": rows, "silent_in_repeats": r}, indent=1), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
