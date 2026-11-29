"""Stage 4, step 1 (docs/monitor_plan.md 7): the layer 2 and 3 monitor signals of every flight of open evaluation
runs (src/car_follow/signals.py), computed from the flight records. No simulator: nothing is flown again.

Writes outputs/failure_map/signals/<run>/<trial>_<lang>.npz (local only) and prints, per run, how often each signal
says something and the compute time per tick. With --check N it also cuts N flights per run short at several ticks
and confirms that the signals up to the cut do not change (causality on real records), and that scrambling the
ground-truth fields changes nothing.

Stage 4 never opens a sealed list: runs on calibration, pilot, smoke or main (demo 1's main and calibration too)
are refused, with no option to open them.

Run from the car_follow folder:
    uv run python scripts/flight_signals.py --runs config3_fdev config3_fdevx --check 6
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.failure_labels import FAILURE_SEALED, SEALED, flights  # noqa: E402
from src.car_follow import signals  # noqa: E402

EVAL = ROOT / "outputs" / "demo1_eval"
OUT = ROOT / "outputs" / "failure_map" / "signals"


def refuse_sealed(run, result):
    split = set(result["split"].split("+"))
    sealed = set(SEALED) | set(FAILURE_SEALED)
    folder = result.get("failure_run", "")
    if split & sealed or any(folder == f"lists/{s}" for s in FAILURE_SEALED):
        raise SystemExit(f"{run} flew a sealed list ({result['split']}, {folder or 'demo 1'}): stage 4 does not open it")


def same(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)],
                                                                                            b[~np.isnan(b)])


def check_flight(ev, lock, rng):
    """Cut the record at random ticks after the lock and compare; scramble the ground truth and compare."""
    full = signals.flight_signals(ev, lock)
    n = len(ev["track_id"])
    bad = []
    for upto in sorted(rng.choice(np.arange(lock, n), size=min(6, n - lock), replace=False)):
        part = signals.flight_signals(signals.cut(ev, int(upto)), lock)
        bad += [f"{name}@{upto}" for name in full if not same(part[name], full[name][:upto + 1])]
    scrambled = dict(ev)
    for key in signals.GROUND_TRUTH_KEYS:
        if key in scrambled:
            scrambled[key] = rng.permutation(scrambled[key])
    bad += [f"{name}:ground truth" for name, v in signals.flight_signals(scrambled, lock).items()
            if not same(v, full[name])]
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--check", type=int, default=0, help="flights per run for the causality check")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    for run in args.runs:
        result = json.loads((EVAL / f"{run}.json").read_text(encoding="utf-8"))
        refuse_sealed(run, result)
        out = OUT / run
        out.mkdir(parents=True, exist_ok=True)
        rows = flights(result)
        checked = set(rng.choice(len(rows), size=min(args.check, len(rows)), replace=False).tolist())
        said = {name: [0, 0] for name in signals.SIGNALS}
        seconds, ticks, problems, n_checked = 0.0, 0, [], 0
        for i, (tid, lang, row) in enumerate(rows):
            stem = tid if lang is None else f"{tid}_{lang}"
            ev = dict(np.load(EVAL / run / f"{stem}.npz"))
            pick = row.get("pick")
            lock = pick.get("lock_tick") if pick else None
            t0 = time.perf_counter()
            sig = signals.flight_signals(ev, lock)
            seconds += time.perf_counter() - t0
            ticks += len(ev["track_id"])
            ps = signals.pick_signals(pick)
            np.savez_compressed(out / f"{stem}.npz", lock_tick=np.int32(-1 if lock is None else lock),
                                **sig, **{k: np.float64(v) for k, v in ps.items()})
            if lock is not None:
                for name, v in sig.items():
                    said[name][0] += int(np.isfinite(v[lock:]).sum())
                    said[name][1] += len(v) - lock
            if i in checked and lock is not None:
                n_checked += 1
                problems += [f"{stem} {b}" for b in check_flight(ev, lock, rng)]
        print(f"{run}: {len(rows)} flights, {1000 * seconds / max(ticks, 1):.3f} ms per tick offline "
              f"(whole-flight loops; in flight each tick is computed once)")
        for name, (finite, total) in said.items():
            layer, row_id, agnostic = signals.SIGNALS[name]
            print(f"   {row_id:3} {name:16} {layer:9} says something on {100 * finite / max(total, 1):5.1f}% of ticks "
                  f"after the lock")
        if args.check:
            print(f"   causality and ground-truth check on {n_checked} flights: "
                  f"{'all identical' if not problems else str(len(problems)) + ' differences: ' + ', '.join(problems[:8])}")
        print(f"   wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
