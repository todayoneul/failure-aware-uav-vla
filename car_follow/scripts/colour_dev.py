"""Stage 4, step 3 (docs/monitor_plan.md 4.2 and 7): develop the G1 colour rule (src/car_follow/colour_check.py) on
the saved demo-1 VLM scenes. No simulator.

    fit    the 800 training scenes (outputs/demo1_vlm/train/scenes, seeds 600000+, dev cells)
    check  the 120 check scenes (outputs/demo1_vlm/scenes: VLM dev 100 and the dev 20 start frames)

The labelled cars are each scene's target and look-alikes (same blueprint and colour, so the sentence's family is
theirs) with at least MIN_VISIBLE instance pixels, each in the RF-DETR candidate box that holds it (the box the VLM saw).
Box-only features are what the drone has; mask features (instance pixels) are the upper bound.

The rule's thresholds are searched on the fit scenes only (box-only accuracy), then frozen to
outputs/failure_map/colour_rule.json before the check scenes are scored. Decision 2 (docs/monitor_plan.md 9): if the
check accuracy is under 90%, a nearest-centroid classifier is fitted next.

Decision 2 then (the rule's check accuracy under 90%): `centroid` fits the nearest-centroid classifier
(colour_check.fit_centroids) on the fit cars, reports its 5-fold cross-validated fit accuracy, and adopts it as the
colour model (outputs/failure_map/colour_model.json) if that is at least the rule's fit accuracy; the choice is
written before the check scenes are scored with it.

Run from the car_follow folder:
    uv run python scripts/colour_dev.py fit
    uv run python scripts/colour_dev.py check
    uv run python scripts/colour_dev.py centroid
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.car_follow import colour_check as cc  # noqa: E402

VLM = ROOT / "outputs" / "demo1_vlm"
OUT = ROOT / "outputs" / "failure_map"
RULE = OUT / "colour_rule.json"
MIN_VISIBLE = 200
GRID = {"centre_frac": (0.7, 0.8, 0.9, 1.0), "light_pct": (25, 50, 75)}
SEARCH = {"chroma_min": np.arange(2.0, 30.1, 0.5), "light_black": np.arange(20.0, 80.1, 1.0),
          "light_white": np.arange(40.0, 100.1, 1.0)}


def sentence_family(text):
    words = text.lower().split()
    found = [w for w in words if w in cc.FAMILIES]
    return found[0] if found else None


def scenes(part):
    if part == "fit":
        folder, cand = VLM / "train" / "scenes", VLM / "train" / "candidates_rfdetr-small.json"
    else:
        folder, cand = VLM / "scenes", VLM / "candidates_rfdetr-small.json"
    cands = json.loads(cand.read_text(encoding="utf-8"))
    for sid in sorted(cands):
        meta = json.loads((folder / f"{sid}.json").read_text(encoding="utf-8"))
        if part == "fit":
            fam = meta["family"]
            labelled = [c["id"] for c in meta["cars"] if c["role"] in ("target", "lookalike")]
        else:
            fam = sentence_family(meta["sentence"]["en"])
            labelled = [meta["target_id"], *meta["lookalike_ids"]]
        yield sid, folder, fam, labelled, cands[sid]


def cars_of(part):
    """[(scene, family, car id, box, rgb crop source)] with the image and mask loaded lazily per scene."""
    out = []
    for sid, folder, fam, labelled, cand in scenes(part):
        img = np.asarray(Image.open(folder / f"{sid}.png").convert("RGB"))
        ids = np.load(folder / f"{sid}.npz")["ids"]
        boxes = cand["boxes"]
        for cid in labelled:
            mask = ids == cid
            if mask.sum() < MIN_VISIBLE:
                continue
            best, share = None, 0.0
            for i, b in enumerate(boxes):
                x0, y0, x1, y1 = (int(round(v)) for v in b)
                sub = ids[max(0, y0):y1, max(0, x0):x1]
                inside = (sub == cid).sum()
                others = max((sub == o).sum() for o in labelled if o != cid) if len(labelled) > 1 else 0
                if inside > others and inside / mask.sum() > share:
                    best, share = i, inside / mask.sum()
            if best is None or share < 0.5:
                continue
            x0, y0, x1, y1 = boxes[best]
            ox, oy = max(0, int(round(x0))), max(0, int(round(y0)))
            out.append({"scene": sid, "family": fam, "car": int(cid), "box": [x0 - ox, y0 - oy, x1 - ox, y1 - oy],
                        "crop": img[oy:int(round(y1)), ox:int(round(x1))].copy(), "mask_rgb": img[mask].copy()})
    return out


def feats(cars, centre_frac, light_pct):
    rule = dict(cc.DEFAULT_RULE, centre_frac=centre_frac, light_pct=light_pct)
    mask = []
    for c in cars:
        rgb = c["mask_rgb"]
        mask.append(cc.features(rgb, cc.srgb_to_lab(rgb), light_pct) if len(rgb) >= cc.MIN_PIXELS else None)
    return [cc.box_features(c["crop"], c["box"], rule) for c in cars], mask


def decide(F, rule):
    return [cc.family(f, rule) for f in F]


def fast_search(F, truth, base):
    """Accuracy over the threshold grid, vectorised (hard rule = argmax of family_probs at the thresholds)."""
    light = np.array([f["light"] if f else np.nan for f in F])
    chroma = np.array([f["chroma"] if f else np.nan for f in F])
    hue = [cc.hue_family(f["hue"]) if f and f["hue"] is not None else None for f in F]
    truth = np.array(truth)
    hue_ok = np.array([h == t for h, t in zip(hue, truth)])
    has_hue = np.array([h is not None for h in hue])
    best = (-1, None)
    for cmin in SEARCH["chroma_min"]:
        chromatic = has_hue & (chroma >= cmin)
        right_chrom = chromatic & hue_ok
        for lb in SEARCH["light_black"]:
            for lw in SEARCH["light_white"]:
                if lw <= lb:
                    continue
                ach = np.where(light < lb, "black", np.where(light >= lw, "white", "gray"))
                right = right_chrom | (~chromatic & (ach == truth) & ~np.isnan(light))
                acc = right.mean()
                if acc > best[0]:
                    best = (acc, dict(base, chroma_min=float(cmin), light_black=float(lb), light_white=float(lw)))
    return best


def report(name, cars, F, rule):
    pred = decide(F, rule)
    truth = [c["family"] for c in cars]
    right = [p == t for p, t in zip(pred, truth)]
    fams = sorted(set(truth))
    print(f"  {name}: {sum(right)}/{len(right)} = {np.mean(right):.4f}  (no colour: {sum(p is None for p in pred)})")
    conf = {t: {} for t in fams}
    for p, t in zip(pred, truth):
        conf[t][p] = conf[t].get(p, 0) + 1
    for t in fams:
        n = sum(conf[t].values())
        print(f"     {t:7} {conf[t].get(t, 0):4}/{n:4}  " +
              ", ".join(f"{p}:{k}" for p, k in sorted(conf[t].items(), key=lambda x: -x[1]) if p != t))
    return {"right": int(sum(right)), "cars": len(right), "accuracy": round(float(np.mean(right)), 4),
            "confusion": conf}


def centroid():
    fitted = json.loads(RULE.read_text(encoding="utf-8"))
    checked = json.loads((OUT / "colour_check.json").read_text(encoding="utf-8"))
    if checked["check_box"]["accuracy"] >= 0.9:
        raise SystemExit("the rule reached 90% on the check scenes: no classifier (decision 2)")
    model_path = OUT / "colour_model.json"
    if model_path.exists():
        raise SystemExit(f"{model_path.relative_to(ROOT)} exists: the choice is made once")
    rule = fitted["rule"]
    cars = cars_of("fit")
    F, _ = feats(cars, rule["centre_frac"], rule["light_pct"])
    keep = [i for i, f in enumerate(F) if f is not None]
    vec = np.array([F[i]["vector"] for i in keep])
    fam = np.array([cars[i]["family"] for i in keep])
    scenes_ = np.array([cars[i]["scene"] for i in keep])
    folds = np.array([int(sid.split("-")[-1]) % 5 for sid in scenes_])   # by scene, so a scene's cars stay together
    right = 0
    for f in range(5):
        m = cc.fit_centroids(vec[folds != f], fam[folds != f], rule)
        right += sum(cc.family({"vector": v.tolist()}, m) == t for v, t in zip(vec[folds == f], fam[folds == f]))
    cv = right / len(keep)
    model = cc.fit_centroids(vec, fam, rule)
    rule_fit = fitted["fit_box"]["accuracy"]
    adopt = cv >= rule_fit
    print(f"nearest centroid: 5-fold (by scene) fit accuracy {cv:.4f} vs the rule's fit accuracy {rule_fit:.4f} -> "
          f"{'adopted' if adopt else 'not adopted, the rule stays'}")
    fit_rep = report("fit box-only (centroid, in-sample)", cars, F, model)
    chosen = model if adopt else rule
    model_path.write_text(json.dumps({"model": "centroid" if adopt else "rule", "rule": chosen,
                                      "centroid_cv_fit_accuracy": round(cv, 4), "rule_fit_accuracy": rule_fit,
                                      "centroid_fit_in_sample": fit_rep}, indent=1), encoding="utf-8")
    print(f"wrote {model_path.relative_to(ROOT)} (before the check scenes are scored)")
    cars = cars_of("check")
    F, M = feats(cars, rule["centre_frac"], rule["light_pct"])
    out = {"model": "centroid", "check_box": report("check box-only (centroid)", cars, F, model),
           "check_mask": report("check mask (centroid)", cars, M, model)}
    for part in ("dev", "vlmdev"):
        idx = [i for i, c in enumerate(cars) if c["scene"].startswith(part + "-")]
        out[f"check_box_{part}"] = report(f"check box-only {part} (centroid)", [cars[i] for i in idx],
                                          [F[i] for i in idx], model)
    (OUT / "colour_check_centroid.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["fit", "check", "centroid"])
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.what == "centroid":
        return centroid()
    if args.what == "fit":
        if RULE.exists():
            raise SystemExit(f"{RULE.relative_to(ROOT)} exists: the rule is fitted once")
        cars = cars_of("fit")
        truth = [c["family"] for c in cars]
        print(f"fit: {len(cars)} labelled cars in {len({c['scene'] for c in cars})} scenes")
        best = (-1, None)
        for cf, lp in itertools.product(GRID["centre_frac"], GRID["light_pct"]):
            F, _ = feats(cars, cf, lp)
            acc, rule = fast_search(F, truth, dict(cc.DEFAULT_RULE, centre_frac=cf, light_pct=lp))
            print(f"  centre_frac {cf}, light_pct {lp}: best box-only fit accuracy {acc:.4f} at {rule}")
            if acc > best[0]:
                best = (acc, rule)
        rule = best[1]
        F, M = feats(cars, rule["centre_frac"], rule["light_pct"])
        out = {"fitted_on": "outputs/demo1_vlm/train/scenes (800 scenes, box-only accuracy)", "rule": rule,
               "fit_box": report("fit box-only", cars, F, rule), "fit_mask": report("fit mask", cars, M, rule)}
        RULE.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"wrote {RULE.relative_to(ROOT)}")
    else:
        fitted = json.loads(RULE.read_text(encoding="utf-8"))
        rule = fitted["rule"]
        cars = cars_of("check")
        print(f"check: {len(cars)} labelled cars in {len({c['scene'] for c in cars})} scenes, rule {rule}")
        F, M = feats(cars, rule["centre_frac"], rule["light_pct"])
        out = {"rule": rule, "check_box": report("check box-only", cars, F, rule),
               "check_mask": report("check mask", cars, M, rule)}
        for part in ("dev", "vlmdev"):
            idx = [i for i, c in enumerate(cars) if c["scene"].startswith(part + "-")]
            out[f"check_box_{part}"] = report(f"check box-only {part}", [cars[i] for i in idx], [F[i] for i in idx],
                                              rule)
        (OUT / "colour_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"wrote {(OUT / 'colour_check.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
