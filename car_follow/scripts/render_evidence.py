"""Stage 4, steps 4 and 5 (docs/monitor_plan.md 3.5 and 7): draw the drone's camera image of open flights again and
keep, per box, what layer 1 of the monitor reads (colour features, appearance features). The flight records hold no
image, so the recorded traffic is replayed and the RGB and instance cameras are put at the drone's logged pose
(as scripts/demo1_scene.py does). Nothing is flown or decided again.

    pick   the pick frame of every flight: outputs/failure_map/render/<run>/pick/<trial>_<lang>.png and .npz (instance
           ids), and pick.json. Fidelity check: RF-DETR-Small runs again on the drawn frame and each recorded pick
           candidate box must be matched by a new candidate box with IoU >= MIN_IOU; a flight that fails is marked and
           its features are not used.
    full   every tick of every flight: outputs/failure_map/render/<run>/full/<trial>_<lang>.npz with, for each
           recorded detection (det_* of the flight record, same order) and for the tracking box (per tick):
               colour features (src/car_follow/colour_check.py, the frozen rule's centre and percentile)
               a Lab histogram of the box's centre (8 x 4 x 4 bins)
               RF-DETR-Small's DINOv2 encoder features averaged over the box, every APPEARANCE_EVERY ticks
               (all three: src/car_follow/appearance.py)
               gt_owner: the recorded car under the box (ground truth, for analysis only; the monitor never reads it)
           and the share of boxed ticks whose re-measured owner matches the scored owner (fidelity).
           No image is kept.

Runs on a sealed list (failure calibration, pilot, smoke, main; demo 1 main and calibration) are refused, with no
option to open them.

Run from the car_follow folder:
    uv run python scripts/render_evidence.py pick --runs config3_fdev config3_fdevx
    uv run python scripts/render_evidence.py full --runs config3_fdev config3_fdevx
"""
import argparse
import json
import sys
import time
from pathlib import Path

import carla
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.demo1_follow import HZ  # noqa: E402
from scripts.failure_labels import flights, sources  # noqa: E402
from scripts.flight_signals import refuse_sealed  # noqa: E402
from src.car_follow import detector, first_pick, replay, scorer, sim, tracker, trials  # noqa: E402
from src.car_follow.appearance import APPEARANCE_EVERY, HIST_SIZE, Appearance, colour_row  # noqa: E402

EVAL = ROOT / "outputs" / "demo1_eval"
OUT = ROOT / "outputs" / "failure_map" / "render"
COLOUR_RULE = ROOT / "outputs" / "failure_map" / "colour_rule.json"
WARMUP_TICKS = 2
MIN_IOU = 0.9


class Cameras:
    def __init__(self, world):
        cam = trials.CAMERA
        t = carla.Transform()
        self.rgb = sim.camera(world, "sensor.camera.rgb", cam["width"], cam["height"], cam["fov"], t)
        self.seg = sim.camera(world, "sensor.camera.instance_segmentation", cam["width"], cam["height"], cam["fov"], t)

    def place(self, pos, yaw, pitch):
        t = carla.Transform(carla.Location(*map(float, pos)), carla.Rotation(pitch=float(pitch), yaw=float(yaw)))
        self.rgb[0].set_transform(t)
        self.seg[0].set_transform(t)

    def read(self, frame):
        return sim.bgr(sim.frame_at(self.rgb[1], frame)), sim.instance_ids(sim.frame_at(self.seg[1], frame))

    def destroy(self):
        for s, _ in (self.rgb, self.seg):
            s.stop()
            s.destroy()


def draw(world, rp, cams, z, k, warm):
    """(bgr, ids) of tick k at the logged pose; `warm` ticks first with everything held (new-camera frames)."""
    cams.place(z["log_position"][k], z["log_yaw"][k], z["log_pitch"][k])
    for _ in range(warm):
        rp.apply(k, wait=True)
        world.tick()
    rp.apply(k, wait=True)
    return cams.read(world.tick())


def match(recorded, found):
    """Greedy one-to-one IoU of each recorded box with the found boxes."""
    used, ious = set(), []
    for r in recorded:
        best, bi = 0.0, None
        for i, f in enumerate(found):
            if i not in used:
                v = detector.iou(r, f)
                if v > best:
                    best, bi = v, i
        if bi is not None:
            used.add(bi)
        ious.append(round(best, 4))
    return ious


def render_pick(world, client, run, result, by_id, traffic, det, out):
    rows = {}
    for tid, lang, row in flights(result):
        stem = f"{tid}_{lang}"
        pick = row.get("pick")
        if not pick:
            rows[stem] = {"pick": None}
            continue
        rec = dict(np.load(traffic / f"{tid}.npz"))
        z = np.load(EVAL / run / f"{stem}.npz")
        world.reset_all_traffic_lights()
        rp = replay.Replay(client, world, rec, by_id[tid])
        cams = Cameras(world)
        try:
            bgr, ids = draw(world, rp, cams, z, int(pick["tick"]), WARMUP_TICKS)
        finally:
            cams.destroy()
            rp.destroy()
            world.tick()
        boxes = det.detect(detector.Frame(bgr, ids, tuple(rp.ids)))
        dets = [tracker.Detection(b.xyxy, b.score, None) for b in boxes]
        found = [dets[i].box for i in first_pick.candidate_indices(dets)]
        ious = match(pick["boxes"], found)
        owners = [int(scorer.box_owner(ids, b, rp.ids)[0]) for b in pick["boxes"]]
        cv2.imwrite(str(out / f"{stem}.png"), bgr)
        np.savez_compressed(out / f"{stem}.npz", ids=ids, car_ids=np.asarray(rp.ids))
        rows[stem] = {"tick": int(pick["tick"]), "ious": ious, "faithful": bool(min(ious) >= MIN_IOU),
                      "found": len(found), "recorded": len(pick["boxes"]), "owners": owners,
                      "kinds": [str(rec["kind"][o]) if o >= 0 else "none" for o in owners]}
        print(f"  {stem}: IoU {min(ious):.3f}{'' if min(ious) >= MIN_IOU else '  NOT faithful'}", flush=True)
    return rows


def render_full(world, client, run, result, by_id, traffic, app, rule, out, skip_done):
    done = {}
    for tid, lang, row in flights(result):
        stem = f"{tid}_{lang}"
        path = out / f"{stem}.npz"
        if skip_done and path.exists():
            continue
        w0 = time.monotonic()
        rec = dict(np.load(traffic / f"{tid}.npz"))
        z = np.load(EVAL / run / f"{stem}.npz")
        n = len(z["log_t"])
        det_tick, det_box = z["det_tick"], z["det_box"]
        nd = len(det_tick)
        d_col = np.full((nd, 3), np.nan)
        d_hist = np.full((nd, HIST_SIZE), np.nan, np.float32)
        d_app, d_owner = None, np.full(nd, -2, np.int32)
        t_col = np.full((n, 3), np.nan)
        t_hist = np.full((n, HIST_SIZE), np.nan, np.float32)
        t_app, t_owner = None, np.full(n, -2, np.int32)
        same = boxed = 0
        world.reset_all_traffic_lights()
        rp = replay.Replay(client, world, rec, by_id[tid])
        cams = Cameras(world)
        try:
            for k in range(n):
                bgr, ids = draw(world, rp, cams, z, k, WARMUP_TICKS if k == 0 else 0)
                rgb = np.ascontiguousarray(bgr[:, :, ::-1])
                idx = np.flatnonzero(det_tick == k)
                tbox = z["box"][k] if np.isfinite(z["box"][k]).all() else None
                for i in idx:
                    d_col[i], d_hist[i] = colour_row(rgb, det_box[i], rule)
                    d_owner[i] = scorer.box_owner(ids, tuple(det_box[i]), rp.ids)[0]
                if tbox is not None:
                    t_col[k], t_hist[k] = colour_row(rgb, tbox, rule)
                    t_owner[k] = scorer.box_owner(ids, tuple(tbox), rp.ids)[0]
                    boxed += 1
                    same += int(t_owner[k] == z["owner"][k])
                if k % APPEARANCE_EVERY == 0:
                    boxes = [det_box[i] for i in idx] + ([tbox] if tbox is not None else [])
                    if boxes:
                        feats = app(rgb, boxes)
                        if d_app is None:
                            d_app = np.full((nd, feats.shape[1]), np.nan, np.float16)
                            t_app = np.full((n, feats.shape[1]), np.nan, np.float16)
                        d_app[idx] = feats[:len(idx)]
                        if tbox is not None:
                            t_app[k] = feats[-1]
        finally:
            cams.destroy()
            rp.destroy()
            world.tick()
        np.savez_compressed(path, det_colour=d_col, det_hist=d_hist, det_app=d_app if d_app is not None else
                            np.zeros((nd, 0), np.float16), gt_det_owner=d_owner, tgt_colour=t_col, tgt_hist=t_hist,
                            tgt_app=t_app if t_app is not None else np.zeros((n, 0), np.float16),
                            gt_tgt_owner=t_owner, appearance_every=np.int32(APPEARANCE_EVERY),
                            centre_frac=np.float64(rule["centre_frac"]), light_pct=np.int32(rule["light_pct"]))
        done[stem] = {"owner_same": same, "boxed": boxed, "seconds": round(time.monotonic() - w0, 1)}
        print(f"  {stem}: owner re-measured same on {same}/{boxed} boxed ticks, {done[stem]['seconds']} s",
              flush=True)
    return done


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["pick", "full"])
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--resume", action="store_true", help="full: skip flights already written")
    p.add_argument("--no-start", action="store_true")
    args = p.parse_args()
    results = {}
    for run in args.runs:
        results[run] = json.loads((EVAL / f"{run}.json").read_text(encoding="utf-8"))
        refuse_sealed(run, results[run])
        if "failure_run" not in results[run]:
            raise SystemExit(f"{run} is not a failure trial run")
    rule = json.loads(COLOUR_RULE.read_text(encoding="utf-8"))["rule"]
    with sim.session(trials.MAP, hz=HZ, start=not args.no_start) as (client, world, _tm):
        sim.clear(client, world)
        world.tick()
        if args.what == "pick":
            det = detector.make("rfdetr-small")
        else:
            app = Appearance()
        for run, result in results.items():
            by_id, traffic = sources(result)
            out = OUT / run / args.what
            out.mkdir(parents=True, exist_ok=True)
            w0 = time.monotonic()
            print(f"{run}: {args.what}", flush=True)
            if args.what == "pick":
                rows = render_pick(world, client, run, result, by_id, traffic, det, out)
                (OUT / run / "pick.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
                made = [r for r in rows.values() if r.get("pick") is not None or "ious" in r]
                faithful = sum(r.get("faithful", False) for r in made)
                print(f"{run}: {faithful}/{len(made)} pick frames faithful (IoU >= {MIN_IOU}), "
                      f"{time.monotonic() - w0:.0f} s", flush=True)
            else:
                done = render_full(world, client, run, result, by_id, traffic, app, rule, out, args.resume)
                log = OUT / run / "full.json"
                old = json.loads(log.read_text(encoding="utf-8")) if log.exists() else {}
                old.update(done)
                log.write_text(json.dumps(old, indent=1), encoding="utf-8")
                print(f"{run}: {len(done)} flights drawn, {time.monotonic() - w0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
