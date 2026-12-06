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

    # 2. Silent ID switch -> SwitchRecover ray-anchored 3D reset -> back on true target (with visible alarm banner)
    sw_vid = SRC / "rec_switch_open5_A2_02_v2.mp4"
    if sw_vid.exists():
        imgs = mg.frames(sw_vid, [(17.5, 18.6, 1.0), (18.6, 19.7, 0.45), (19.7, 22.0, 1.0)],
                         fps=6.5, width=520, card_s=0.8, hold_s=1.0)
        p = OUT / "demo_gif_switch_recover.gif"
        mg.write_gif(imgs, p, fps=6.5, colours=96)
        cv2.imwrite(str(SRC / "check_switch_recover_alarm.jpg"), imgs[int(len(imgs) * 0.38)])
        cv2.imwrite(str(SRC / "check_switch_recover_done.jpg"), imgs[int(len(imgs) * 0.78)])
        print(f"Wrote {p.name} ({p.stat().st_size / 1e6:.2f} MB, {len(imgs)} frames)")

    # 3. Wrong initial pick -> Redesignate (fixed overlay: no "정지 · None")
    rd_vid = SRC / "rec_rd_A2_028_v2.mp4"
    if rd_vid.exists():
        imgs = mg.frames(rd_vid, [(0.0, 4.5, 0.75)], fps=7.0, width=520, card_s=0.8, hold_s=1.0)
        p = OUT / "demo_gif_redesignate.gif"
        mg.write_gif(imgs, p, fps=7.0, colours=96)
        cv2.imwrite(str(SRC / "check_rd_fixed.jpg"), imgs[int(len(imgs) * 0.36)])
        print(f"Wrote {p.name} ({p.stat().st_size / 1e6:.2f} MB, {len(imgs)} frames)")

    # 4. Pure End-to-End VLA closed-loop tracking (gen-A3-01 ko: 100% hold, 1.67 m error, car visible throughout)
    vla_vid = SRC / "vla_gen-A3-01_ko.mp4"
    if vla_vid.exists():
        imgs = raw_frames(vla_vid, [(1.0, 6.0, 1.0), "20초 뒤: 교차로·곡선 구간을 RGB+문장만으로 추종", (24.0, 32.0, 1.4)],
                          fps=6.5, width=540, card_s=0.9, hold_s=1.0)
        p = OUT / "demo_gif_vla_tracking.gif"
        mg.write_gif(imgs, p, fps=6.5, colours=96)
        cv2.imwrite(str(SRC / "check_vla_tracking.jpg"), imgs[int(len(imgs) * 0.7)])
        print(f"Wrote {p.name} ({p.stat().st_size / 1e6:.2f} MB, {len(imgs)} frames)")


if __name__ == "__main__":
    main()

