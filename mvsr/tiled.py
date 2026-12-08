"""The single-image model on frames larger than its training crops: tile-wise inference.

The single-image models are trained on crops that all arrive at the network as 200 px images (simlib.load_crop
resamples the larger windows); on a whole 512 px frame M2_mix darkens the image by 3.8 % outside the highlights, on the
200 px crops it does not (实验记录 §10.1).  So the frame is cut into tiles of the training size with 50 % overlap, the
model runs on every tile, and the tiles are blended with a Hann window.  The frame is reflected by one stride at every
border first, so that no real pixel lies on the edge of a tile, where the window is zero.

    python -I tiled.py     # checks with dummy models: a model that halves its input halves the whole frame, &c.
"""
from __future__ import annotations

import math
import sys

import torch
import torch.nn.functional as F

TILE, STRIDE = 200, 100  # the size every training crop arrives at (simlib.OUT), and half of it


def tiled_predict(single, x, tile=TILE, stride=STRIDE, batch=4):
    """`single` (called like lrc_train's models: single(x, use_refine=True, detach_physics=True)["pred"]) on every frame
    of x (B, 3, H, W) tile-wise -> (B, 3, H, W)."""
    b, _, h, w = x.shape
    ph, pw = (stride * (2 + -(-n // stride)) for n in (h, w))  # one stride of reflection at every border
    img = F.pad(x, (stride, pw - w - stride, stride, ph - h - stride), mode="reflect")
    ramp = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(tile, device=x.device, dtype=torch.float32) / (tile - 1))
    win = (ramp[:, None] * ramp[None, :])[None, None]
    out, weight = torch.zeros_like(img), torch.zeros(b, 1, ph, pw, device=x.device)
    tiles = [(top, left, img[..., top:top + tile, left:left + tile]) for top in range(0, ph - tile + 1, stride) for left in range(0, pw - tile + 1, stride)]
    for i in range(0, len(tiles), batch):
        part = tiles[i:i + batch]
        preds = single(torch.cat([t for _, _, t in part]), use_refine=True, detach_physics=True)["pred"].clamp(0, 1).reshape(len(part), b, 3, tile, tile)
        for (top, left, _), p in zip(part, preds):
            out[..., top:top + tile, left:left + tile] += p * win
            weight[..., top:top + tile, left:left + tile] += win
    return (out / weight)[..., stride:stride + h, stride:stride + w]


if __name__ == "__main__":
    torch.set_num_threads(4)
    x = torch.rand(2, 3, 512, 512)
    checks = {"identity": (lambda t, **kw: {"pred": t}, x), "half": (lambda t, **kw: {"pred": 0.5 * t}, 0.5 * x),
              "square": (lambda t, **kw: {"pred": t.square()}, x.square())}
    for name, (model, want) in checks.items():
        got = tiled_predict(model, x)
        print(f"{name:<9} max error {float((got - want).abs().max()):.2e}")
    # every real pixel is covered well: a model that returns one wherever it is called gives the sum of the window weights
    ones = tiled_predict(lambda t, **kw: {"pred": torch.ones_like(t)}, x)
    print(f"coverage of the real pixels (weight sum): min {float(ones.min()):.4f}, max {float(ones.max()):.4f}")
    odd = tiled_predict(lambda t, **kw: {"pred": t}, torch.rand(1, 3, 500, 473))  # sides that are not multiples of the stride
    print(f"odd sides (500 x 473): shape {tuple(odd.shape)}")
