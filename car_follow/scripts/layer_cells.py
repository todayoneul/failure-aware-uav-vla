"""Stage 4, step 6 (docs/monitor_plan.md 3.4, table 4): each layer alone at its dev threshold (10% per-flight false
alarm on the fit flights, k = 1), by failure cell: first pick (colour-blind, target not a candidate), silent switch or
drift by distractor level (twin, near_twin, other), loss by condition. Detection within 5 s of t_fail and in the whole
window. Uses scripts/monitor_offline.py's loading and evaluation unchanged. No simulator.

Run from the car_follow folder:
    uv run python scripts/layer_cells.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import monitor_offline as mo  # noqa: E402
from src.car_follow import monitor as mon  # noqa: E402


def cell(row):
    g, lab = row["group"], row["labels"]
    if g == "first_pick":
        return "first_pick/colour_blind" if row.get("target_is_candidate") else "first_pick/not_candidate"
    if g == "silent":
        return f"silent/{lab['conditions']['distractor']}"
    if g == "loss":
        return f"loss/{lab['conditions']['condition']}"
    return None


def main():
    colour_rule = json.loads((mo.OUT / "colour_rule.json").read_text(encoding="utf-8"))["rule"]
    pick_rows = mo.pick_table(["pick_check", "pick_check_checkset"])
    rows = mo.load(mo.FIT_RUNS, colour_rule, pick_rows)
    for r in rows:
        pr = pick_rows.get((r["run"], r["trial"], r["lang"]))
        r["target_is_candidate"] = bool(pr and pr["kind"] == "colour_blind")
    ranks = mo.fit_ranks(rows)
    prep = mo.Prepared(rows, ranks)
    by_layer = {}
    for name in mo.candidates(rows):
        by_layer.setdefault((mon.ALL_SIGNALS.get(name) or mon.PICK[name])[0], []).append(name)
    cells = sorted({cell(r) for r in rows if r["group"]})
    out = {}
    for layer, names in by_layer.items():
        sc = prep.scores(names, 1)
        tau, fa = prep.dev_tau(sc)
        out[layer] = {"tau": tau, "false_alarm": fa, "signals": names, "cells": {}}
        for c in cells:
            members = [(it, s) for it, s in zip(prep.items, sc) if it["row"]["group"] and cell(it["row"]) == c]
            whole = sum(prep.detect(it, rm, pu, tau)[0] for it, (rm, pu) in members)
            five = sum(prep.detect(it, rm, pu, tau, 5.0)[0] for it, (rm, pu) in members)
            out[layer]["cells"][c] = {"flights": len(members), "within_5s": five, "whole_window": whole}
    print("cell".ljust(26) + "".join(f"{layer:>16}" for layer in out))
    for c in cells:
        n = out[next(iter(out))]["cells"][c]["flights"]
        print(f"{c:20} ({n:2})" + "".join(
            f"{v['cells'][c]['within_5s']:>9} / {v['cells'][c]['whole_window']:<4}" for v in out.values()))
    print("(within 5 s of t_fail / whole window), taus: " + ", ".join(f"{k} {v['tau']:.4f}" for k, v in out.items()))
    (mo.OUT / "layer_cells.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("wrote outputs/failure_map/layer_cells.json")


if __name__ == "__main__":
    main()
