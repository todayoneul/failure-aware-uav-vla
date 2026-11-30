"""Stage 4, step 4 (docs/monitor_plan.md 4.2 and 7): layer 1's check of the first pick, on the drawn pick frames of
open runs (scripts/render_evidence.py pick). No simulator.

    G1  colour mismatch of the picked box: 1 - p(the sentence's colour family) (src/car_follow/colour_check.py with the
        rule frozen in outputs/failure_map/colour_rule.json)
    G2  how many pick candidates have the sentence's colour family (0: the pick cannot be verified; 2 or more: the
        sentence's relation words must decide). Colour only: the car-type word is not checked.

"First pick doubt" from layer 1 is G1 >= PICK_RULE['g1_tau'] or G2 == 0. The rule is written to
outputs/failure_map/pick_rule.json before the first computation and checked on every later one. Pick frames that
failed the fidelity check (IoU < 0.9) are reported and left out.

Run from the car_follow folder:
    uv run python scripts/pick_check.py --runs config3_fdev config3_fdevx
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
from scripts.failure_labels import flights, sources  # noqa: E402
from scripts.flight_signals import refuse_sealed  # noqa: E402
from src.car_follow import colour_check as cc, failure_metrics as fm  # noqa: E402

EVAL = ROOT / "outputs" / "demo1_eval"
OUT = ROOT / "outputs" / "failure_map"
RENDER = OUT / "render"
RULE = OUT / "pick_rule.json"
PICK_RULE = {"g1_tau": 0.5, "doubt": "G1 >= g1_tau or G2 == 0", "s3_clear_at_least": 8.173,
             "targets": "colour-blind wrong picks flagged >= 12 of 16; right picks flagged <= 5% (monitor_plan 7)"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixed_rule():
    code = {c: sha(ROOT / c) for c in ("scripts/pick_check.py", "src/car_follow/colour_check.py")}
    body = {"pick_rule": PICK_RULE, "colour_rule_sha256": sha(OUT / "colour_rule.json"), "code_sha256": code}
    if not RULE.exists():
        RULE.write_text(json.dumps(dict(body, written="before the first pick check"), indent=1), encoding="utf-8")
        print(f"wrote {RULE.relative_to(ROOT)}")
        return
    old = json.loads(RULE.read_text(encoding="utf-8"))
    if {k: old[k] for k in body} != body:
        raise SystemExit("pick_check.py, colour_check.py or the colour rule changed since pick_rule.json was written")


def sentence_family(text):
    found = [w for w in text.lower().replace(",", " ").split() if w in cc.FAMILIES]
    return found[0] if found else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--name", default="pick_check")
    args = p.parse_args()
    fixed_rule()
    rule = json.loads((OUT / "colour_rule.json").read_text(encoding="utf-8"))["rule"]
    rows = []
    for run in args.runs:
        result = json.loads((EVAL / f"{run}.json").read_text(encoding="utf-8"))
        refuse_sealed(run, result)
        by_id, _ = sources(result)
        drawn = json.loads((RENDER / run / "pick.json").read_text(encoding="utf-8"))
        for tid, lang, row in flights(result):
            pick = row.get("pick")
            stem = f"{tid}_{lang}"
            if not pick:
                continue
            fam = sentence_family(by_id[tid]["sentence"]["en"])
            d = drawn[stem]
            rgb = np.asarray(Image.open(RENDER / run / "pick" / f"{stem}.png").convert("RGB"))
            feats = [cc.box_features(rgb, b, rule) for b in pick["boxes"]]
            preds = [cc.family(f, rule) for f in feats]
            g1 = cc.mismatch(feats[pick["top"]], fam, rule)
            g2 = sum(q == fam for q in preds)
            right = bool(pick["right"] and pick.get("track_started", True))
            kind = "right" if right else ("colour_blind" if pick.get("target_is_candidate") else "not_candidate")
            lr = pick.get("log_ratio")
            s3 = not (lr is not None and pick.get("candidates", 0) >= 2 and lr >= PICK_RULE["s3_clear_at_least"])
            rows.append({"run": run, "trial": tid, "lang": lang, "kind": kind, "family": fam,
                         "picked_family": preds[pick["top"]], "candidate_families": preds, "g1": round(g1, 4),
                         "g2": int(g2), "s3_flag": bool(s3), "faithful": d["faithful"], "min_iou": min(d["ious"]),
                         "picked_owner_kind": d["kinds"][pick["top"]]})
    good = [r for r in rows if r["faithful"]]
    print(f"{len(rows)} picks, {len(good)} with a faithful drawn frame "
          f"({len(rows) - len(good)} left out: {[(r['trial'], r['lang'], r['min_iou']) for r in rows if not r['faithful']]})")
    summary = {"rule": PICK_RULE, "picks": len(rows), "faithful": len(good), "by_kind": {}}
    for kind in ("colour_blind", "not_candidate", "right"):
        sel = [r for r in good if r["kind"] == kind]
        g1f = [r["g1"] >= PICK_RULE["g1_tau"] for r in sel]
        g2z = [r["g2"] == 0 for r in sel]
        doubt = [a or b for a, b in zip(g1f, g2z)]
        s3 = [r["s3_flag"] for r in sel]
        both = [a or b for a, b in zip(doubt, s3)]
        g2c = {}
        for r in sel:
            g2c[r["g2"]] = g2c.get(r["g2"], 0) + 1
        summary["by_kind"][kind] = {
            "picks": len(sel), "g1_flag": fm._rate(sum(g1f), len(sel)), "g2_zero": sum(g2z),
            "layer1_doubt": fm._rate(sum(doubt), len(sel)), "s3_flag": fm._rate(sum(s3), len(sel)),
            "layer1_or_s3": fm._rate(sum(both), len(sel)), "g2_counts": dict(sorted(g2c.items())),
            "picked_family_vs_sentence": {f"{r['family']}->{r['picked_family']}": 0 for r in sel}}
        for r in sel:
            summary["by_kind"][kind]["picked_family_vs_sentence"][f"{r['family']}->{r['picked_family']}"] += 1
        b = summary["by_kind"][kind]
        print(f"  {kind:13} {len(sel):3} picks: G1 flag {b['g1_flag']['k']}, G2 = 0 {b['g2_zero']}, "
              f"layer-1 doubt {b['layer1_doubt']['k']} ({b['layer1_doubt']['rate']}), S3 flag {b['s3_flag']['k']}, "
              f"layer 1 or S3 {b['layer1_or_s3']['k']}; G2 {b['g2_counts']}")
        print(f"      sentence -> picked box colour: {b['picked_family_vs_sentence']}")
    cb, rt = summary["by_kind"]["colour_blind"], summary["by_kind"]["right"]
    summary["targets_met"] = {"colour_blind_flagged_12_of_16": cb["layer1_doubt"]["k"] >= 12,
                              "right_false_flag_at_most_5pct": bool((rt["layer1_doubt"]["rate"] or 0) <= 0.05)}
    print(f"  targets: {summary['targets_met']}")
    (OUT / f"{args.name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    print(f"wrote {(OUT / f'{args.name}.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
