"""GIFs for the READMEs, cut from the demo program's local screen recordings (scripts/demo_app.py --video; all three
are open dev trials, the recordings stay local). Each GIF stacks the drone camera (top) over the chase view and the
map (bottom) so the overlay text stays readable at the README's width; a short card marks a jump in time.

Run from the car_follow folder:
    uv run python scripts/make_readme_gifs.py
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "demo_app"
OUT = ROOT / "outputs" / "examples"
FONT = "C:/Windows/Fonts/malgunbd.ttf"

# (name, recording, parts); a part is (start s, end s, speed) or a card text
GIFS = [
    ("demo_gif_switch_alarm", "check_v3_A2-033.mp4",
     [(0.0, 2.5, 1.0), "25초 뒤: 흰 승합차 대기열", (27.5, 31.0, 1.0)]),
    ("demo_gif_occlusion_loss", "check_A3.mp4",
     [(0.0, 3.0, 1.0), "22초 뒤: 목표가 고가도로 아래로 들어감", (25.0, 29.0, 1.0)]),
    ("demo_gif_redesignate", "check_rd_A2-028.mp4",
     [(0.0, 4.5, 0.75)]),
]
SRC_FPS = 20.0


def stacked(frame, width):
    """1440x540 demo frame -> camera (960x540) over [chase | map] (each 480x270), scaled to `width`."""
    cam, chase, mapv = frame[:, :960], frame[:270, 960:], frame[270:, 960:]
    out = np.vstack([cam, np.hstack([chase, mapv])])
    h = int(round(out.shape[0] * width / out.shape[1]))
    return cv2.resize(out, (width, h), interpolation=cv2.INTER_AREA)


def card(shape, text):
    img = Image.new("RGB", (shape[1], shape[0]), (24, 26, 30))
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, max(18, shape[1] // 30))
    w = d.textbbox((0, 0), text, font=f)[2]
    d.text(((shape[1] - w) / 2, shape[0] / 2 - f.size), text, font=f, fill=(235, 235, 235))
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def frames(video, parts, fps, width, card_s, hold_s):
    cap = cv2.VideoCapture(str(video))
    out = []
    for part in parts:
        if isinstance(part, str):
            out += [card(out[-1].shape, part)] * int(round(card_s * fps))
            continue
        a, b, speed = part
        n = int(round((b - a) / speed * fps))
        for i in range(n):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round((a + i * speed / fps) * SRC_FPS)))
            ok, f = cap.read()
            if not ok:
                break
            out.append(stacked(f, width))
    out += [out[-1]] * int(round(hold_s * fps))
    return out


def write_gif(imgs, path, fps, colours):
    """One palette for the whole GIF (from every 4th frame), no dithering (flat rendered colours compress well). The
    scene is mostly grey road, so the saturated overlay colours (alarm red, lock-on green, candidate yellow, map
    orange) are weighted up in the sample to get palette entries of their own."""
    rgb = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in imgs]
    px = np.vstack([np.asarray(im) for im in rgb[::4]]).reshape(-1, 3)
    hsv = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    sat = px[(hsv[:, 1] > 110) & (hsv[:, 2] > 110)]
    if len(sat):
        px = np.vstack([px, np.tile(sat, (max(1, len(px) // (3 * len(sat))), 1))])
    pal = Image.fromarray(px.reshape(-1, 1, 3)).quantize(colors=colours, method=Image.Quantize.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in rgb]
    q[0].save(path, save_all=True, append_images=q[1:], duration=int(round(1000 / fps)), loop=0, optimize=True,
              disposal=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fps", type=float, default=8)
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--card-s", type=float, default=1.5)
    p.add_argument("--hold-s", type=float, default=1.5)
    p.add_argument("--colours", type=int, default=128)
    p.add_argument("--only", nargs="*")
    args = p.parse_args()
    for name, video, parts in GIFS:
        if args.only and name not in args.only:
            continue
        imgs = frames(SRC / video, parts, args.fps, args.width, args.card_s, args.hold_s)
        path = OUT / f"{name}.gif"
        write_gif(imgs, path, args.fps, args.colours)
        print(f"{path.relative_to(ROOT)}  {len(imgs)} frames  {imgs[0].shape[1]}x{imgs[0].shape[0]}  "
              f"{path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
