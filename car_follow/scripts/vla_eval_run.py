"""Closed-loop CARLA evaluation (and optional online DAgger collection) for Backbone 2 End-to-End VLA.

Flies CarFollowVLA purely from 3 RGB frames + natural-language sentence + camera gimbal pitch
(zero detector, zero tracker, zero depth map, zero ground truth; velocity and previous action are
omitted in vla_v2's prompt). Evaluates behavioral target hold, target visibility, goal distance
error, behavioral silent switch rate, occlusion loss rate, inference Hz, and H1 VLA signals
(vis_low = 1 - p_visible from the visibility head, and STAC temporal action consistency).

Optionally saves DAgger corrective episodes (--dagger-out) by logging the privileged teacher's
optimal action at every state visited by the VLA (never feeding teacher actions into the VLA!).

Run from car_follow/:
    uv run python scripts/vla_eval_run.py --ckpt outputs/vla_models/vla_v1/best --set demo1_dev --out outputs/vla_eval/vla_v1_demo1_dev.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import carla
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import demo_app as app  # noqa: E402
from scripts.demo1_eval import FAILURE_OUT  # noqa: E402
from scripts.demo1_follow import DT, HZ, OUT as FOLLOW_OUT, select  # noqa: E402
from src.car_follow import (clearance, drone, follow, gpu_order, replay, screen, sim, trials,  # noqa: E402
                            vla_eval, vla_policy as vp)

CAM = trials.CAMERA
DCAM = clearance.DepthCamera()
STRIDE = vp.DECISION_STRIDE
CHUNK_K = vp.CHUNK_K


def fly_vla_episode(client, world, vla, trial, rec, sentence, max_ticks=900, dagger_dir=None, video_path=None):
    """Run one closed-loop End-to-End VLA flight in CARLA."""
    T = min(len(rec["pos"]), max_ticks)
    limits = drone.Limits()
    state = follow.start_state(trial["drone_start"])
    rp = replay.Replay(client, world, rec, trial)
    target_id = rp.ids[0]

    # Optional teacher (ONLY used to record DAgger labels if dagger_dir is set, NEVER fed to VLA!)
    teacher = follow.Follower(limits) if dagger_dir is not None else None
    tguard = clearance.AltitudeGuard(DCAM) if dagger_dir is not None else None
    track = {
        "position": rec["pos"][:T, 0],
        "yaw": rec["rot"][:T, 0, 1],
        "aim": rec["pos"][:T, 0] + np.array([0.0, 0.0, 0.75]),
    }

    cams = {}
    writer = None
    if video_path is not None:
        Path(video_path).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), HZ, (CAM["width"], CAM["height"]))

    log = {"position": np.zeros((T, 3)), "velocity": np.zeros((T, 3)), "yaw": np.zeros(T), "pitch": np.zeros(T)}
    target_px = np.zeros(T, dtype=int)
    vis_prob = np.full(T, np.nan)
    stac_arr = np.full(T, np.nan)
    infer_ms = []

    rgb_ref = None
    rgb_ring = {}
    prev_act = np.zeros(vp.ACTION_DIM, dtype=np.float32)
    prev_chunk = None
    cur_cmd = drone.Command(np.zeros(3), state.yaw, state.pitch)
    cur_uv = (0.5, 0.5)
    cur_vis = 1.0
    cur_stac = 0.0

    # DAgger recording buffers
    dg_frames, dg_cmds, dg_states, dg_aux = [], [], [], []
    if dagger_dir is not None:
        Path(dagger_dir).mkdir(parents=True, exist_ok=True)

    try:
        def pose():
            p = state.position
            return carla.Transform(carla.Location(float(p[0]), float(p[1]), float(p[2])),
                                   carla.Rotation(pitch=float(state.pitch), yaw=float(state.yaw), roll=0.0))
        def dpose():
            p = state.position
            return carla.Transform(carla.Location(float(p[0]), float(p[1]), float(p[2])),
                                   carla.Rotation(pitch=float(DCAM.mount_pitch), yaw=float(state.yaw), roll=0.0))
        cams["rgb"] = sim.camera(world, "sensor.camera.rgb", CAM["width"], CAM["height"], CAM["fov"], pose())
        cams["ids"] = sim.camera(world, "sensor.camera.instance_segmentation",
                                 CAM["width"], CAM["height"], CAM["fov"], pose())
        if dagger_dir is not None:
            cams["depth"] = sim.camera(world, "sensor.camera.depth", DCAM.width, DCAM.height, DCAM.fov, dpose())
        for _ in range(2):
            rp.apply(0)
            world.tick()
            for _, q in cams.values():
                sim.frame_at(q, world.get_snapshot().frame)

        for k in range(T):
            rp.apply(k)
            cams["rgb"][0].set_transform(pose())
            cams["ids"][0].set_transform(pose())
            if "depth" in cams:
                cams["depth"][0].set_transform(dpose())
            frame = world.tick()
            bgr = sim.bgr(sim.frame_at(cams["rgb"][1], frame))
            ids_img = sim.instance_ids(sim.frame_at(cams["ids"][1], frame))
            tpx = int((ids_img == target_id).sum())
            target_px[k] = tpx

            log["position"][k] = state.position
            log["velocity"][k] = state.velocity
            log["yaw"][k] = state.yaw
            log["pitch"][k] = state.pitch

            if dagger_dir is not None:
                depth = sim.depth_m(sim.frame_at(cams["depth"][1], frame))
                tp_k, ty_k, aim_k = track["position"][k], float(track["yaw"][k]), track["aim"][k]
                dec = tguard.update(depth, state.position, state.yaw, state.velocity, tp_k[2] + follow.ABOVE_M, aim_k, DT)
                tcmd, _ = teacher.command(state, tp_k, ty_k, aim_k, DT, offset=dec.offset)
                dg_cmds.append(tcmd)
                dg_states.append((state.position.copy(), state.velocity.copy(), float(state.yaw), float(state.pitch)))
                cam_now = screen.Camera(state.position, state.yaw, state.pitch, CAM["width"], CAM["height"], CAM["fov"])
                uv_pts, d_v = cam_now.project(np.array([aim_k]))
                vis_gt = 1.0 if tpx >= 50 else 0.0
                if vis_gt > 0.5 and d_v[0] > 0.1:
                    dg_aux.append((float(np.clip(uv_pts[0, 0] / CAM["width"], 0, 1)),
                                   float(np.clip(uv_pts[0, 1] / CAM["height"], 0, 1)), vis_gt))
                else:
                    dg_aux.append((0.5, 0.5, vis_gt))

            if k % STRIDE == 0:
                rgb_s = vp.resize_rgb(bgr, is_bgr=True)
                if rgb_ref is None:
                    rgb_ref = rgb_s
                rgb_ring[k] = rgb_s
                rgb_prev = rgb_ring.get(max(0, k - 2 * STRIDE), rgb_ref)
                # Drop old cached frames
                if k - 4 * STRIDE in rgb_ring and k - 4 * STRIDE != 0:
                    del rgb_ring[k - 4 * STRIDE]

                if dagger_dir is not None:
                    fn = f"f_{k:04d}.jpg"
                    cv2.imwrite(str(Path(dagger_dir) / fn), rgb_s[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
                    dg_frames.append((k, fn))

                v_body = vp.body_velocity(state.velocity, state.yaw)
                t0 = time.perf_counter()
                pred = vla.predict(rgb_ref, rgb_prev, rgb_s, sentence, v_body, state.pitch, prev_act)
                infer_ms.append((time.perf_counter() - t0) * 1000.0)
                chunk = pred["chunk"]
                cur_stac = vp.stac_score(prev_chunk, chunk)
                prev_chunk = chunk
                prev_act = chunk[0]
                cur_uv = tuple(float(x) for x in pred["uv"])
                cur_vis = float(pred["vis_prob"])
                cur_cmd = vp.body_action_to_command(chunk[0], state.yaw, state.pitch)

            vis_prob[k] = cur_vis
            stac_arr[k] = cur_stac

            if writer is not None:
                vis_img = bgr.copy()
                cx, cy = int(cur_uv[0] * CAM["width"]), int(cur_uv[1] * CAM["height"])
                col = (80, 220, 80) if cur_vis >= 0.5 else (40, 40, 230)
                cv2.circle(vis_img, (cx, cy), 10, col, 2)
                cv2.putText(vis_img, f"VLA t={k*DT:4.1f}s vis={cur_vis:.2f} stac={0.0 if np.isnan(cur_stac) else cur_stac:.3f}",
                            (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                writer.write(vis_img)

            state = drone.step(state, cur_cmd, limits, DT)
    finally:
        for s, _ in cams.values():
            s.stop()
            s.destroy()
        if writer is not None:
            writer.release()
        rp.destroy()
        world.tick()

    # Save DAgger episode if requested
    if dagger_dir is not None and dg_frames:
        steps = []
        pa = np.zeros(vp.ACTION_DIM, dtype=np.float32)
        ref_fn = dg_frames[0][1]
        fn_map = {k: fn for k, fn in dg_frames}
        for k, fn in dg_frames:
            if k + (CHUNK_K - 1) * STRIDE >= T:
                break
            _, vel_w, yaw_k, pitch_k = dg_states[k]
            v_body = vp.body_velocity(vel_w, yaw_k)
            chunk = [vp.world_to_body_action(dg_cmds[k + j * STRIDE], yaw_k, pitch_k).tolist() for j in range(CHUNK_K)]
            prev_fn = fn_map.get(max(0, k - 2 * STRIDE), ref_fn)
            u_n, v_n, vis = dg_aux[k]
            steps.append({
                "k": k, "ref": ref_fn, "prev": prev_fn, "cur": fn,
                "vel_body": [round(float(x), 3) for x in v_body],
                "pitch": round(pitch_k, 2),
                "prev_act": [round(float(x), 4) for x in pa],
                "chunk": [[round(float(x), 4) for x in row] for row in chunk],
                "aux": [round(u_n, 4), round(v_n, 4), float(vis)],
            })
            pa = np.asarray(chunk[0], dtype=np.float32)
        meta = {"trial": trial["id"], "perturb": "dagger", "sentence": trial["sentence"], "steps": len(steps)}
        (Path(dagger_dir) / "episode.json").write_text(json.dumps({"meta": meta, "steps": steps}), encoding="utf-8")

    summary = vla_eval.summarize_vla_flight(log, rec, target_px, vis_prob, stac_arr)
    summary["infer_ms_mean"] = round(float(np.mean(infer_ms)), 1) if infer_ms else None
    summary["decision_hz"] = round(1000.0 / float(np.mean(infer_ms)), 1) if infer_ms else None
    return summary


def load_eval_set(set_name, limit=None):
    if set_name == "demo1_dev":
        items = []
        for tr in select("dev", None):
            tp = FOLLOW_OUT / "traffic" / "rec1" / f"{tr['id']}.npz"
            if tp.exists():
                items.append((tr, tp))
    else:
        tdir = FAILURE_OUT / set_name / "trials"
        trdir = FAILURE_OUT / set_name / "traffic"
        items = [(json.loads(p.read_text(encoding="utf-8")), trdir / f"{p.stem}.npz")
                 for p in sorted(tdir.glob("*.json")) if (trdir / f"{p.stem}.npz").exists()]
    return items[:limit] if limit else items


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--set", required=True, help="demo1_dev or failure_trials subfolder (e.g. open3_a2, open3_mix, lists/dev)")
    p.add_argument("--out", required=True)
    p.add_argument("--langs", nargs="+", default=["en", "ko"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-ticks", type=int, default=900)
    p.add_argument("--dagger-out", default=None)
    p.add_argument("--video-dir", default=None)
    args = p.parse_args()

    items = load_eval_set(args.set, limit=args.limit)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = {"ckpt": args.ckpt, "set": args.set, "langs": args.langs, "flights": []}

    with sim.session(trials.MAP, hz=HZ, start=True, offscreen=True) as (client, world, _):
        sim.clear(client, world)
        world.tick()
        gpu_order.wait_settled()
        vla = vp.CarFollowVLA(checkpoint=args.ckpt, trainable=False)
        for trial, tp in items:
            rec = dict(np.load(tp))
            for lang in args.langs:
                sent = trial["sentence"][lang]
                dg = None if args.dagger_out is None else (ROOT / args.dagger_out / f"dg__{trial['id']}__{lang}")
                vid = None if args.video_dir is None else (ROOT / args.video_dir / f"vla_{trial['id']}_{lang}.mp4")
                t0 = time.time()
                res = fly_vla_episode(client, world, vla, trial, rec, sent, max_ticks=args.max_ticks,
                                      dagger_dir=dg, video_path=vid)
                row = {"trial": trial["id"], "condition": trial.get("condition", "clean"),
                       "language": lang, "sentence": sent, "wall_s": round(time.time() - t0, 1), **res}
                out["flights"].append(row)
                print(json.dumps({k: row[k] for k in (
                    "trial", "language", "target_hold_rate", "goal_error_mean_m",
                    "behavioral_switch", "occlusion_loss", "vis_low_normal_med",
                    "vis_low_switch_med", "vis_low_loss_med", "infer_ms_mean"
                )}), flush=True)
                out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    fl = out["flights"]
    def _mean_nn(key):
        v = [f[key] for f in fl if f.get(key) is not None]
        return None if not v else round(float(np.mean(v)), 4)

    out["summary"] = {
        "flights": len(fl),
        "mean_target_hold": _mean_nn("target_hold_rate"),
        "mean_target_visible": _mean_nn("target_visible_rate"),
        "mean_goal_error_m": _mean_nn("goal_error_mean_m"),
        "behavioral_switches": sum(f["behavioral_switch"] for f in fl),
        "occlusion_losses": sum(f["occlusion_loss"] for f in fl),
        "mean_infer_ms": _mean_nn("infer_ms_mean"),
        "vis_low_normal_mean": _mean_nn("vis_low_normal_med"),
        "vis_low_switch_mean": _mean_nn("vis_low_switch_med"),
        "vis_low_loss_mean": _mean_nn("vis_low_loss_med"),
        "stac_normal_mean": _mean_nn("stac_normal_med"),
        "stac_switch_mean": _mean_nn("stac_switch_med"),
        "stac_loss_mean": _mean_nn("stac_loss_med"),
    }
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("SUMMARY", json.dumps(out["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

