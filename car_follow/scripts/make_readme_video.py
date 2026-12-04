"""One H.264 highlight video of the demo program for the README, cut from its local screen recordings
(scripts/demo_app.py --scenario ... --video; open dev trials only). The file stays local (outputs/demo_app/) and is
uploaded by hand through GitHub's web editor, which plays it inline (10 MB on a free plan); see the README.

Run from the car_follow folder:
    uv run python scripts/make_readme_video.py [--crf 30]
"""
import argparse
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "demo_app"
FONT, FONT_R = "C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/malgun.ttf"
FPS = 20

# (title, subtitle, recording, [(start s, end s, speed) or a card text])
CLIPS = [
    ("1  조용한 ID switch 의심 → 정지", "흰 승합차 대기열에서 추정 위치가 앞차 쪽으로 밀림 (fdev-A2-033)",
     "ui_A2-033.mp4", [(0.0, 4.0, 1.0), "25초 뒤: 신호 대기열", (27.0, 33.0, 1.0)]),
    ("2  가림으로 목표를 놓침 → 정지, 유형 확정", "고가도로 아래 (fdev-A3-001, 한국어 문장)",
     "ui_A3-001.mp4", [(0.0, 4.0, 1.0), "22초 뒤: 고가도로 아래로", (24.5, 30.5, 1.0)]),
    ("3  처음 고른 차가 틀림 → 재지정", "색이 맞는 후보 중에서 다시 고름 (fdev-A2-028)",
     "ui_A2-028.mp4", [(0.0, 6.0, 0.75)]),
]


def card(size, title, sub=None):
    w, h = size
    img = Image.new("RGB", (w, h), (23, 25, 28))
    d = ImageDraw.Draw(img)
    f1, f2 = ImageFont.truetype(FONT, 34), ImageFont.truetype(FONT_R, 20)
    tw = d.textbbox((0, 0), title, font=f1)[2]
    d.text(((w - tw) / 2, h / 2 - (40 if sub else 20)), title, font=f1, fill=(235, 235, 232))
    if sub:
        sw = d.textbbox((0, 0), sub, font=f2)[2]
        d.text(((w - sw) / 2, h / 2 + 14), sub, font=f2, fill=(160, 162, 165))
    return np.asarray(img)


def frames(video, parts, size):
    cap = cv2.VideoCapture(str(video))
    for part in parts:
        if isinstance(part, str):
            yield from [card(size, part)] * int(1.2 * FPS)
            continue
        a, b, speed = part
        for i in range(int(round((b - a) / speed * FPS))):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round((a + i * speed / FPS) * FPS)))
            ok, f = cap.read()
            if not ok:
                break
            yield cv2.cvtColor(cv2.resize(f, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--crf", type=int, default=30)
    p.add_argument("--width", type=int, default=1440)
    p.add_argument("--out", default=str(SRC / "readme_highlights.mp4"))
    args = p.parse_args()
    size = (args.width, int(round(540 * args.width / 1440 / 2)) * 2)
    out = av.open(args.out, "w", options={"movflags": "+faststart"})
    st = out.add_stream("libx264", rate=FPS)
    st.width, st.height, st.pix_fmt = size[0], size[1], "yuv420p"
    st.options = {"crf": str(args.crf), "preset": "slow"}

    def put(rgb):
        for pkt in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")):
            out.mux(pkt)

    for f in [card(size, "자연어 지시 드론 추적 · 실패 감지와 대응", "CARLA 시연 프로그램, 공개 dev 시험")] * int(2.5 * FPS):
        put(f)
    for title, sub, video, parts in CLIPS:
        for f in [card(size, title, sub)] * int(2.0 * FPS):
            put(f)
        last = None
        for last in frames(SRC / video, parts, size):
            put(last)
        for _ in range(int(1.0 * FPS)):
            put(last)
    for pkt in st.encode():
        out.mux(pkt)
    out.close()
    mb = Path(args.out).stat().st_size / 1e6
    print(f"{args.out}  {size[0]}x{size[1]}  {mb:.2f} MB")


if __name__ == "__main__":
    main()
