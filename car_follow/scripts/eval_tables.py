"""Report tables of the stage 5 evaluation (docs/eval_plan.md 5), from flight records and eval_rule.json.

eval_stage5.py report keeps only the summaries; the plan also asks for the share detected within 5 s of t_fail per
failure group. This script recomputes the per-flight rows with the same frozen functions (eval_stage5.scores,
monitor.alarm, failure_metrics.flight_metrics, monitor.declare, monitor_v2.confirm), refuses to go on unless its
summaries equal the stored ones exactly, and then adds the 5 s rates. It decides nothing and changes no threshold.

Run from the car_follow folder:
    uv run python scripts/eval_tables.py --stored outputs/failure_map/eval_main.json --runs config3_fmain --open-sealed
    uv run python scripts/eval_tables.py --stored outputs/failure_map/eval_report_config3_open2_a2_config3_open2_mix.json \
        --runs config3_open2_a2 config3_open2_mix
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import eval_stage5 as e  # noqa: E402
from src.car_follow import failure_metrics as fm, monitor as mon, monitor_v2 as v2  # noqa: E402

NAMES = {"no_monitor": "감시 없음", "self_only": "자기 신뢰도만", "kinematic_only": "운동만", "geometry_only": "기하만",
         "grounding_only": "지정 확인만", "all_layers": "세 층 전체", "all_minus_grounding": "세 층 − 지정",
         "all_minus_kinematic": "세 층 − 운동", "all_minus_geometry": "세 층 − 기하", "all_minus_self": "세 층 − 자기 신뢰도",
         "monitor_v2": "감시기 v2"}
ORDER = ["monitor_v2", "no_monitor", "self_only", "kinematic_only", "geometry_only", "grounding_only", "all_layers",
         "all_minus_grounding", "all_minus_kinematic", "all_minus_geometry", "all_minus_self"]
GROUPS = {"silent": "조용한 바뀜·이탈", "loss": "가림 소실", "first_pick": "처음 지정 틀림"}
WITHIN_S = 5.0


def rows_of(rule, fl):
    out = {}
    rows_none = []
    for name, (chosen, ranks, pmap, version) in e.comparators(rule).items():
        tau = rule["calibration"]["comparators"][name]["threshold"]["tau"]
        rows = []
        for f in fl:
            total, layers, pu = e.scores(f, chosen, ranks, pmap)
            alarm = mon.alarm(total, tau, e.K, f.lock, pu) if math.isfinite(tau) else np.zeros(len(total), bool)
            r = fm.flight_metrics(f.lab, alarm)
            if r["failure"] is not None and r["detected"]:
                a = next(int(t) for t in np.flatnonzero(alarm) if t >= e._window_lo(f))
                u = {n: ranks[n](f.sig[n]) for n in e.tick_names(chosen)}
                d = mon.declare(a, layers, u, tau, f.lock, pu, f.box_present, None)
                if version >= 2:
                    d = v2.confirm(d, a, f.box_present, layers.get("geometry"), tau)
                r["declared"] = e.DECLARED_AS[d]
            rows.append(r)
            if name == "monitor_v2":
                rows_none.append(fm.flight_metrics(f.lab, np.zeros(len(total), bool)))
        out[name] = rows
    out["no_monitor"] = rows_none
    return out


def pct(r):
    return f"{r['k']}/{r['n']} ({100 * r['rate']:.0f}%)" if r["n"] else "–"


def ci(r):
    return f"{100 * r['ci95'][0]:.0f}–{100 * r['ci95'][1]:.0f}%" if r["n"] else "–"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stored", required=True, help="eval_main.json or an eval_report_*.json of the same runs")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--open-sealed", action="store_true")
    p.add_argument("--out", default=None, help="JSON out (default: next to --stored, *_tables.json)")
    args = p.parse_args()
    rule = json.loads(e.EVAL_RULE.read_text(encoding="utf-8"))
    e.check_code(rule)
    stored = json.loads(Path(args.stored).read_text(encoding="utf-8"))
    if stored["runs"] != args.runs:
        raise SystemExit(f"--runs {args.runs} differ from the stored runs {stored['runs']}")
    fl = e.load(args.runs, args.open_sealed)
    trial_of = [f.tid for f in fl]
    rows = rows_of(rule, fl)
    for name, rs in rows.items():
        again = json.loads(json.dumps(fm.summarize(rs, trial_of), default=float))
        if again != stored["comparators"][name]["summary"]:
            raise SystemExit(f"{name}: recomputed summary differs from {args.stored}")
    print(f"recomputed summaries equal the stored ones ({len(rows)} comparators, {len(fl)} flights)")

    table = {"stored": args.stored, "runs": args.runs, "flights": len(fl), "comparators": {}}
    for name in ORDER:
        s = stored["comparators"][name]["summary"]
        g5 = {}
        for g in GROUPS:
            gr = [r for r in rows[name] if r["failure"] is not None and fm.group_of(r["failure"]) == g]
            k = sum(bool(r["detected"]) and r["delay_s"] <= WITHIN_S for r in gr)
            g5[g] = fm._rate(k, len(gr))
        table["comparators"][name] = {"tau": stored["comparators"][name]["tau"], "within_5s": g5}

    print("\n**오경보** (비행 단위, 괄호 안 95% 구간)\n")
    print("| 감시기 | τ | 비행당 오경보 | 95% 구간 | 엄격 | 시험 단위 |")
    print("|---|---|---|---|---|---|")
    for name in ORDER:
        s, t = stored["comparators"][name]["summary"], stored["comparators"][name]["tau"]
        print(f"| {NAMES[name]} | {'–' if t is None else f'{t:.6f}'} | {pct(s['false_alarm'])} | {ci(s['false_alarm'])} "
              f"| {pct(s['false_alarm_strict'])} | {pct(s['trial_false_alarm'])} |")
    for g, gname in GROUPS.items():
        n = stored["comparators"]["monitor_v2"]["summary"]["by_group"][g]["flights"]
        print(f"\n**{gname}** ({n}회)\n")
        print("| 감시기 | 감지 | 95% 구간 | 5초 안 | 지연 중앙값 | 선행 경보 | 모르고 따라간 시간 | 유형 정확도 |")
        print("|---|---|---|---|---|---|---|---|")
        for name in ORDER:
            b = stored["comparators"][name]["summary"]["by_group"][g]
            w = table["comparators"][name]["within_5s"][g]
            lead, wrong = b["lead"], b["wrong_follow_s"]
            ta = b.get("type_accuracy")
            print(f"| {NAMES[name]} | {pct(b['detected'])} | {ci(b['detected'])} | {pct(w)} | "
                  f"{'–' if lead['delay_s_median'] is None else str(lead['delay_s_median']) + ' s'} | {lead['early']} | "
                  f"{'–' if wrong is None else str(wrong['total']) + ' s'} | {'–' if ta is None else pct(ta)} |")
    out = Path(args.out) if args.out else Path(args.stored).with_name(Path(args.stored).stem + "_tables.json")
    out.write_text(json.dumps(table, indent=1, default=float), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
