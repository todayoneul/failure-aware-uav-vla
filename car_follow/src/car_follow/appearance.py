"""Layer 1 box features (docs/monitor_plan.md 4.2): the colour features of src/car_follow/colour_check.py, a Lab
histogram of the box's centre, and RF-DETR-Small's DINOv2 encoder features averaged over the box (no new weights).
Used both on drawn-again frames (scripts/render_evidence.py) and in flight (src/car_follow/shadow.py)."""
from pathlib import Path

import cv2
import numpy as np

from . import colour_check as cc

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "assets" / "models" / "rfdetr" / "rf-detr-small.pth"
APPEARANCE_EVERY = 4        # 5 Hz at 20 Hz
HIST_BINS = (8, 4, 4)
HIST_SIZE = int(np.prod(HIST_BINS))
HIST_RANGE = ((0.0, 100.0), (-40.0, 40.0), (-40.0, 40.0))
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def colour_row(rgb, box, rule):
    """[light, chroma, hue] (NaN if none) and the Lab histogram of the box's centre (NaN if too small)."""
    px = cc.car_pixels(rgb, box, rule["centre_frac"])
    if px is None:
        return np.full(3, np.nan), np.full(HIST_SIZE, np.nan, np.float32)
    f = cc.features(*px, rule["light_pct"])
    hist, _ = np.histogramdd(px[1], bins=HIST_BINS, range=HIST_RANGE)
    hist = (hist.ravel() / max(1.0, hist.sum())).astype(np.float32)
    return np.array([f["light"], f["chroma"], np.nan if f["hue"] is None else f["hue"]]), hist


class Appearance:
    """RF-DETR-Small's DINOv2 encoder: the last feature map, averaged over each box."""

    def __init__(self, device="cuda"):
        import torch
        import rfdetr
        src = rfdetr.RFDETRSmall(pretrain_weights=str(WEIGHTS))
        self.res = int(src.model_config.resolution)
        self.device = device
        self.encoder = src.model.model.backbone[0].encoder.to(device).eval()
        self.torch = torch

    def __call__(self, rgb, boxes):
        t = self.torch
        h, w = rgb.shape[:2]
        x = cv2.resize(rgb, (self.res, self.res), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        with t.no_grad():
            feats = self.encoder(t.from_numpy(x.transpose(2, 0, 1)[None].astype(np.float32)).to(self.device))
        fmap = feats[-1][0].float()                       # (C, H', W')
        c, fh, fw = fmap.shape
        out = np.full((len(boxes), c), np.nan, np.float32)
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            a, b = int(np.floor(x0 / w * fw)), int(np.ceil(x1 / w * fw))
            u, v = int(np.floor(y0 / h * fh)), int(np.ceil(y1 / h * fh))
            a, u = max(0, min(a, fw - 1)), max(0, min(u, fh - 1))
            b, v = max(a + 1, min(b, fw)), max(u + 1, min(v, fh))
            out[i] = fmap[:, u:v, a:b].mean(dim=(1, 2)).cpu().numpy()
        return out
