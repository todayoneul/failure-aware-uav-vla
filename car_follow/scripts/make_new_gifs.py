"""Build GitHub-ready GIFs for Overpass Recovery, Silent Switch Recovery, and End-to-End VLA tracking.

Reuses the stacked layout and colour-weighted palette of scripts/make_readme_gifs.py.
Run from car_follow/:
    uv run python scripts/make_new_gifs.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import make_readme_gifs as mg  # noqa: E402

SRC = ROOT / "outputs" / "demo_app"
OUT = ROOT / "outputs" / "examples"


def raw_frames(video, parts, fps, width, card_s=0.9, hold_s=1.0):
    """For 960x540 single-panel VLA recordings (no chase/map side panel)."""
    cap = cv2.VideoCapture(str(video))
    out = []
    for part in parts:
        if isinstance(part, str):
            out += [mg.card(out[-1].shape, part)] * int(round(card_s * fps))
            continue
        a, b, speed = part
        n = int(round((b - a) / speed * fps))
        for i in range(n):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round((a + i * speed / fps) * mg.SRC_FPS)))
            ok, f = cap.read()
            if not ok:
                break
            h = int(round(f.shape[0] * width / f.shape[1]))
            out.append(cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA))
    if out:
        out += [out[-1]] * int(round(hold_s * fps))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. Overpass occlusion -> ReacquireV2 road-corridor 22m search -> true target reacquired
    ov_vid = SRC / "rec_overpass_A3_001.mp4"
    if ov_vid.exists():
        imgs = mg.frames(ov_vid, [(25.5, 36.0, 1.5)], fps=6.5, width=520, card_s=0.8, hold_s=1.0)
        p = OUT / "demo_gif_overpass_recover.gif"
        mg.write_gif(imgs, p, fps=6.5, colours=96)
        cv2.imwrite(str(SRC / "check_overpass_recover.jpg"), imgs[len(imgs) * 2 // 3])
        print(f"Wrote {p.name} ({p.stat().st_size / 1e6:.2f} MB, {len(imgs)} frames)")

    # 2. Silent ID switch -> SwitchRecover ray-anchored 3D reset -> back on true target
    sw_vid = SRC / "rec_switch_open5_A2_02.mp4"
    if sw_vid.exists():
        imgs = mg.frames(sw_vid, [(17.0, 22.0, 1.0)], fps=6.5, width=520, card_s=0.8, hold_s=1.0)
        p = OUT / "demo_gif_switch_recover.gif"
        mg.write_gif(imgs, p, fps=6.5, colours=96)
        cv2.imwrite(str(SRC / "check_switch_recover.jpg"), imgs[len(imgs) // 2])
        print(f"Wrote {p.name} ({p.stat().st_size / 1e6:.2f} MB, {len(imgs)} frames)")

    # 3. Pure End-to-End VLA closed-loop tracking across an overpass (gen-A3-02 ko)
    clip_meta = json.loads((ROOT / "outputs/vla_eval/vla_demo_clip.json").read_text(encoding="utf-8"))
    print("VLA clip flights:", [(f["trial"], f["target_hold_rate"], f["goal_error_mean_m"], f["occlusion_loss"], f["loss_t_s"]) for f in clip_meta["flights"]])
    vla_vid = SRC / "vla_gen-A3-02_ko.mp4"
    if not vla_vid.exists():
        vla_vid = SRC / "vla_gen-A3-01_ko.mp4"
    if vla_vid.exists():
        imgs = raw_frames(vla_vid, [(0.5, 3.5, 1.0), "30초 뒤: 고가도로 구간을 RGB+문장만으로 통과", (34.5, 44.5, 1.8)],
                          fps=6.5, width=540, card_s=0.9, hold_s=1.0)
        p = OUT / "demo_gif_vla_tracking.gif"
        mg.write_gif(imgs, p, fps=6.5, colours=96)
        cv2.imwrite(str(SRC / "check_vla_tracking.jpg"), imgs[-2])
        print(f"Wrote {p.name} ({p.stat().st_size / 1e6:.2f} MB, {len(imgs)} frames)")


if __name__ == "__main__":
    main()

