"""Collect privileged-teacher trajectories for End-to-End VLA training (Backbone 2).

Flies config 1 (GT target + follow.Follower + clearance.Guard) on training trials (never sealed or
held-out evaluation lists), saving 5 Hz resized RGB frames (336x196 JPEG), IMU state, body-frame
5D action chunks (4 future steps at 5 Hz = 0.80 s), and auxiliary (u_tgt, v_tgt, visible) labels.

Includes DART-style smooth state perturbations (optional --perturb pass) so the student VLA sees
off-center / yaw-error states and learns active corrective recentering rather than drifting out of
distribution.

Run from car_follow/:
    uv run python scripts/vla_collect.py --runs vla_train --out outputs/vla_data/train1 --perturb
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import carla
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.demo1_eval import FAILURE_OUT  # noqa: E402
from scripts.demo1_follow import DT, HZ  # noqa: E402
from src.car_follow import (clearance, drone, follow, replay, screen, scorer, sim, trials,  # noqa: E402
                            vla_policy as vp)

CAM = trials.CAMERA
DCAM = clearance.DepthCamera()
STRIDE = vp.DECISION_STRIDE   # 4 ticks = 0.20 s (5 Hz)
CHUNK_K = vp.CHUNK_K          # 4 future steps


def collect_episode(client, world, trial, rec, ep_dir, perturb=False, seed=0, max_ticks=900):
    """Fly one privileged-teacher episode and save 5 Hz frames + step labels."""
    rng = np.random.default_rng(seed)
    T = min(len(rec["pos"]), max_ticks)
    track = {
        "position": rec["pos"][:T, 0],
        "yaw": rec["rot"][:T, 0, 1],
        "aim": rec["pos"][:T, 0] + np.array([0.0, 0.0, 0.75]),
    }
    limits = drone.Limits()
    follower = follow.Follower(limits)
    guard = clearance.AltitudeGuard(DCAM)
    state = follow.start_state(trial["drone_start"])

    rp = replay.Replay(client, world, rec, trial)
    target_id = rp.ids[0]
    cams = {}
    ep_dir.mkdir(parents=True, exist_ok=True)

    # Continuous DART (Laskey et al., CoRL 2017): inject smooth Ornstein-Uhlenbeck velocity & gimbal
    # noise into the EXECUTED drone command during perturbed episodes while recording the clean
    # unperturbed teacher recovery action as the training label. Keeps target visible across u in
    # [0.18, 0.82], v in [0.22, 0.78] so every frame teaches active visual servoing.
    ou_v = np.zeros(3)
    ou_ang = np.zeros(2)

    frames_saved = []
    tick_cmds = []
    tick_states = []
    tick_aux = []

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
        cams["depth"] = sim.camera(world, "sensor.camera.depth", DCAM.width, DCAM.height, DCAM.fov, dpose())
        cams["ids"] = sim.camera(world, "sensor.camera.instance_segmentation",
                                 CAM["width"], CAM["height"], CAM["fov"], pose())
        for _ in range(2):
            rp.apply(0)
            world.tick()
            for _, q in cams.values():
                sim.frame_at(q, world.get_snapshot().frame)

        for k in range(T):
            rp.apply(k)
            cams["rgb"][0].set_transform(pose())
            cams["depth"][0].set_transform(dpose())
            cams["ids"][0].set_transform(pose())
            frame = world.tick()
            bgr = sim.bgr(sim.frame_at(cams["rgb"][1], frame))
            depth = sim.depth_m(sim.frame_at(cams["depth"][1], frame))
            ids_img = sim.instance_ids(sim.frame_at(cams["ids"][1], frame))

            tpos = track["position"][k]
            tyaw = float(track["yaw"][k])
            aim = track["aim"][k]
            dec = guard.update(depth, state.position, state.yaw, state.velocity, tpos[2] + follow.ABOVE_M, aim, DT)
            cmd, _ = follower.command(state, tpos, tyaw, aim, DT, offset=dec.offset)

            # Project true target center for auxiliary grounding + visibility label
            tpx = int((ids_img == target_id).sum())
            vis = 1.0 if tpx >= 50 else 0.0
            cam_now = screen.Camera(state.position, state.yaw, state.pitch, CAM["width"], CAM["height"], CAM["fov"])
            uv_pts, d_v = cam_now.project(np.array([aim]))
            if vis > 0.5 and d_v[0] > 0.1:
                u_norm = float(np.clip(uv_pts[0, 0] / CAM["width"], 0.0, 1.0))
                v_norm = float(np.clip(uv_pts[0, 1] / CAM["height"], 0.0, 1.0))
            else:
                u_norm, v_norm = 0.5, 0.5

            tick_cmds.append(cmd)
            tick_states.append((state.position.copy(), state.velocity.copy(), float(state.yaw), float(state.pitch)))
            tick_aux.append((u_norm, v_norm, vis))

            if k % STRIDE == 0:
                rgb_small = vp.resize_rgb(bgr, is_bgr=True)
                fname = f"f_{k:04d}.jpg"
                cv2.imwrite(str(ep_dir / fname), rgb_small[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
                frames_saved.append((k, fname))

            exec_cmd = cmd
            if perturb and k >= 12:
                ou_v = 0.90 * ou_v + rng.normal(0.0, [1.4, 1.4, 0.35])
                ou_ang = 0.88 * ou_ang + rng.normal(0.0, [2.8, 1.8])
                # Clamp noise if drone drifted > 8 m from ideal goal so target stays in frame
                err_xy = float(np.linalg.norm(state.position[:2] - follow.goal_point(tpos, tyaw)[:2]))
                damp = max(0.0, 1.0 - err_xy / 9.0)
                exec_cmd = drone.Command(
                    cmd.velocity + damp * ou_v,
                    drone.wrap(cmd.yaw + damp * float(ou_ang[0])),
                    float(np.clip(cmd.pitch + damp * float(ou_ang[1]), -85.0, -5.0)),
                )
            state = drone.step(state, exec_cmd, limits, DT)
    finally:
        for s, _ in cams.values():
            s.stop()
            s.destroy()
        rp.destroy()
        world.tick()

    # Build 5 Hz training records with 4-step action chunks in the decision tick's body frame
    steps = []
    prev_act = np.zeros(vp.ACTION_DIM, dtype=np.float32)
    ref_fname = frames_saved[0][1]
    fname_by_k = {k: fn for k, fn in frames_saved}
    for idx, (k, fn) in enumerate(frames_saved):
        if k + (CHUNK_K - 1) * STRIDE >= T:
            break
        _, vel_w, yaw_k, pitch_k = tick_states[k]
        v_body = vp.body_velocity(vel_w, yaw_k)
        chunk = []
        for j in range(CHUNK_K):
            kj = k + j * STRIDE
            chunk.append(vp.world_to_body_action(tick_cmds[kj], yaw_k, pitch_k).tolist())
        prev_k = max(0, k - 2 * STRIDE)
        prev_fn = fname_by_k.get(prev_k, ref_fname)
        u_n, v_n, vis = tick_aux[k]
        steps.append({
            "k": k,
            "ref": ref_fname,
            "prev": prev_fn,
            "cur": fn,
            "vel_body": [round(float(x), 3) for x in v_body],
            "pitch": round(pitch_k, 2),
            "prev_act": [round(float(x), 4) for x in prev_act],
            "chunk": [[round(float(x), 4) for x in row] for row in chunk],
            "aux": [round(u_n, 4), round(v_n, 4), float(vis)],
        })
        prev_act = np.asarray(chunk[0], dtype=np.float32)

    meta = {
        "trial": trial["id"],
        "perturb": perturb,
        "sentence": trial["sentence"],
        "steps": len(steps),
    }
    (ep_dir / "episode.json").write_text(json.dumps({"meta": meta, "steps": steps}), encoding="utf-8")
    return len(steps)


def load_run_trials(run_name):
    tdir = FAILURE_OUT / run_name / "trials"
    trdir = FAILURE_OUT / run_name / "traffic"
    items = []
    for p in sorted(tdir.glob("*.json")):
        tp = trdir / f"{p.stem}.npz"
        if tp.exists():
            items.append((json.loads(p.read_text(encoding="utf-8")), tp))
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="trial folder names under outputs/failure_trials/")
    p.add_argument("--out", default="outputs/vla_data/train1")
    p.add_argument("--perturb", action="store_true", help="also collect a DART-perturbed recovery pass")
    p.add_argument("--dart-only", action="store_true", help="collect only DART-perturbed pass (faster, rich visual servoing)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-ticks", type=int, default=900)
    args = p.parse_args()

    out_root = ROOT / args.out
    out_root.mkdir(parents=True, exist_ok=True)
    all_items = []
    for r in args.runs:
        for tr, tp in load_run_trials(r):
            all_items.append((r, tr, tp))
    if args.limit:
        all_items = all_items[:args.limit]
    print(f"Collecting {len(all_items)} trials (perturb={args.perturb}) -> {out_root}", flush=True)

    total_steps = 0
    t0 = time.time()
    with sim.session(trials.MAP, hz=HZ, start=True, offscreen=True) as (client, world, _):
        sim.clear(client, world)
        world.tick()
        for i, (rname, trial, tp) in enumerate(all_items):
            rec = dict(np.load(tp))
            if args.dart_only:
                passes = [(True, "dart")]
            elif args.perturb:
                passes = [(False, "clean"), (True, "dart")]
            else:
                passes = [(False, "clean")]
            for is_p, tag in passes:
                ep_name = f"{rname.replace('/', '_')}__{trial['id']}__{tag}"
                ep_dir = out_root / ep_name
                if (ep_dir / "episode.json").exists():
                    continue
                n = collect_episode(client, world, trial, rec, ep_dir, perturb=is_p,
                                    seed=i * 17 + (1 if is_p else 0), max_ticks=args.max_ticks)
                total_steps += n
            if (i + 1) % 5 == 0 or i == len(all_items) - 1:
                el = time.time() - t0
                print(f"[{i+1}/{len(all_items)}] total_steps={total_steps} elapsed={el/60:.1f}m", flush=True)
    print(f"Done: {total_steps} steps in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
