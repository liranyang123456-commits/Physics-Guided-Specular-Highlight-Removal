"""Recoverability labels of a v2 sequence: for the pixels of a reference frame (L0), how many other frames of the
sequence show the same surface point unspoiled, and which is the nearest one.

A source shows a point unspoiled when the point is visible there (the depth of the source pixel agrees with the
projected depth), the source pixel is not saturated in any channel, and it is outside the source frame's highlight
mask.  The sources are the frames within +- `window` frames of the reference - every frame for the base lights, the
station frames for the brackets - in all their variants except the intensity brackets (which highlight exactly what L0
highlights, only less clipped).  Nothing is learned and no ground truth beyond the stored depth, poses and masks is
used.

Per reference frame (every `step`-th frame) `recover/%06d.nds`, each (1, H, W):
    count_view       u8   source frames at other poses (viewpoint change, any light; 255 = 255 or more)
    count_view_l0    u8   ... under the coaxial light alone: what a change of viewpoint by itself gives
    count_light      u8   source frames at the same pose with another light (the brackets of the station and the other base lights)
    count_any        u8   count_view + count_light
    nearest          i16  frame offset of the nearest unspoiled source at another pose (-32768: none)
    nearest_variant  u8   index into ``variants`` of that source (0: none)
plus `recover.json` with the variant order, the settings and the shares below.

Shares, over the reference frames, of the pixels inside the L0 highlight mask (and of those saturated in L0): with at
least one unspoiled source by a change of viewpoint, by viewpoint under the coaxial light, by a change of light at
the same pose, and by either.

    python -I -u recover.py <sequence dir> [--step 8] [--window 64] [--mem-fraction 0.2]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvds import io, light  # noqa: E402
from mvds.reader import Sequence  # noqa: E402

KEYS = ("count_view", "count_view_l0", "count_light", "count_any")


class Source:
    """One frame of one variant on the device: what is needed to test its pixels: depth, highlight mask, saturation."""

    def __init__(self, seq, k, v, device):
        g = io.load(seq.root / f"gbuf/{k:06d}.nds")
        rgb = io.load_png(seq.root / f"rgb/{v}/{k:06d}.png")
        self.depth = torch.from_numpy(np.array(g["depth"]))[0].to(device)
        self.mask = torch.from_numpy(np.array(io.load_png(seq.root / f"mask/{v}/{k:06d}.png")[..., 0] > 127)).to(device)
        self.sat = torch.from_numpy(np.array(rgb.max(-1) >= 250)).to(device)
        self.c2w = seq.c2w(k).to(device)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("root")
    p.add_argument("--step", type=int, default=8, help="a reference frame every so many frames")
    p.add_argument("--window", type=int, default=64, help="source frames within +- window frames of the reference")
    p.add_argument("--mem-fraction", type=float, default=0.2)
    a = p.parse_args()
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(a.mem_fraction, 0)
    t0 = time.time()
    seq = Sequence(a.root)
    n, (h, w) = len(seq), seq.res
    fx, cx = float(seq.K[0, 0]), float(seq.K[0, 2])
    fy, cy = float(seq.K[1, 1]), float(seq.K[1, 2])
    every = seq.meta.get("brackets", {}).get("every", a.step)
    variants = [v for v in seq.variants if light.family(v) != "intensity"]
    index = {v: i + 1 for i, v in enumerate(variants)}  # 0 = none
    (seq.root / "recover").mkdir(exist_ok=True)
    tot = {key: np.zeros(4, dtype=np.int64) for key in ("hl", "sat")}  # pixels: [any view, view L0, light, either] with >= 1 source
    n_hl = n_sat = n_ref = 0
    cache: dict = {}

    def source(j, v):
        key = (j, v)
        if key not in cache:
            cache[key] = Source(seq, j, v, dev)
        return cache[key]

    yy, xx = torch.meshgrid(torch.arange(h, device=dev) + 0.5, torch.arange(w, device=dev) + 0.5, indexing="ij")
    for k in range(0, n, a.step):
        for key in [key for key in cache if abs(key[0] - k) > a.window + 1]:
            del cache[key]  # the sources that no later reference frame needs
        g = io.load(seq.root / f"gbuf/{k:06d}.nds")
        depth = torch.from_numpy(np.array(g["depth"]))[0].to(dev)
        obj = depth > 0
        ys, xs = torch.nonzero(obj, as_tuple=True)
        z = depth[ys, xs]
        rays = torch.stack([(xs + 0.5 - cx) / fx, (ys + 0.5 - cy) / fy, torch.ones_like(z)], 1)
        c2w_ref = seq.c2w(k).to(dev)
        points = (rays * z[:, None]) @ c2w_ref[:3, :3].T + c2w_ref[:3, 3][None]
        ref_hl = torch.from_numpy(np.array(io.load_png(seq.root / f"mask/L0/{k:06d}.png")[..., 0] > 127)).to(dev)[obj]
        ref_sat = torch.from_numpy(np.array(io.load_png(seq.root / f"rgb/L0/{k:06d}.png").max(-1) >= 250)).to(dev)[obj]
        out = {key: torch.zeros(len(z), dtype=torch.int32, device=dev) for key in KEYS}
        near, near_var = torch.full((len(z),), 32767, dtype=torch.int32, device=dev), torch.zeros(len(z), dtype=torch.uint8, device=dev)
        for j in range(max(0, k - a.window), min(n, k + a.window + 1)):  # every frame; the brackets exist at the station frames only (seq.has)
            c2w_src = seq.c2w(j).to(dev)
            cam = (points - c2w_src[:3, 3][None]) @ c2w_src[:3, :3]
            zs = cam[:, 2]
            u = (fx * cam[:, 0] / zs.clamp(min=1e-6) + cx).floor().long()
            v_ = (fy * cam[:, 1] / zs.clamp(min=1e-6) + cy).floor().long()
            inside = (zs > 0) & (u >= 0) & (u < w) & (v_ >= 0) & (v_ < h)
            ui, vi = u.clamp(0, w - 1), v_.clamp(0, h - 1)
            for var in [var for var in variants if seq.has(j, var)]:
                if j == k and var == "L0":
                    continue
                s = source(j, var)
                d_nb = s.depth[vi, ui]
                good = inside & (d_nb > 0) & ((d_nb - zs).abs() < 0.015 * zs + 0.004) & ~s.mask[vi, ui] & ~s.sat[vi, ui]
                if j == k:
                    out["count_light"] += good
                else:
                    out["count_view"] += good
                    out["count_any"] += good
                    if var == "L0":
                        out["count_view_l0"] += good
                    closer = good & (abs(j - k) < near.abs())
                    near = torch.where(closer, j - k, near)
                    near_var = torch.where(closer, index[var], near_var)
        out["count_any"] += out["count_light"]
        maps = {key: torch.zeros((1, h, w), dtype=torch.uint8, device=dev) for key in KEYS}
        for key in KEYS:
            maps[key][0, ys, xs] = out[key].clamp(max=255).to(torch.uint8)
        nearest = torch.full((1, h, w), -32768, dtype=torch.int16, device=dev)
        nearest[0, ys, xs] = near.to(torch.int16)
        nv = torch.zeros((1, h, w), dtype=torch.uint8, device=dev)
        nv[0, ys, xs] = near_var
        io.save(seq.root / f"recover/{k:06d}.nds", {key: m.cpu().numpy() for key, m in maps.items()} | dict(nearest=nearest.cpu().numpy(), nearest_variant=nv.cpu().numpy()))
        n_ref += 1
        for name, sel in (("hl", ref_hl), ("sat", ref_sat & ref_hl)):
            npx = int(sel.sum())
            tot[name] += np.array([int((out[key][sel] > 0).sum()) for key in ("count_view", "count_view_l0", "count_light", "count_any")], dtype=np.int64)
            if name == "hl":
                n_hl += npx
            else:
                n_sat += npx
        if n_ref % 16 == 0:
            print(f"recover {seq.root.name}: reference frame {k} ({n_ref} so far), {time.time() - t0:.0f}s", flush=True)
    share = lambda arr, cnt: [round(float(x) / max(cnt, 1), 5) for x in arr]  # noqa: E731
    summary = dict(
        step=a.step, window=a.window, station_every=every, variants=variants,
        criterion="visible (depth within 1.5 % + 0.004), no channel >= 250, outside the highlight mask",
        reference_frames=n_ref, highlight_pixels=n_hl, saturated_highlight_pixels=n_sat,
        highlight_recoverable=dict(by_viewpoint_change=share(tot["hl"], n_hl)[0], by_viewpoint_under_L0=share(tot["hl"], n_hl)[1],
                                   by_light_change_at_same_pose=share(tot["hl"], n_hl)[2], by_either=share(tot["hl"], n_hl)[3]),
        saturated_highlight_recoverable=dict(by_viewpoint_change=share(tot["sat"], n_sat)[0], by_viewpoint_under_L0=share(tot["sat"], n_sat)[1],
                                             by_light_change_at_same_pose=share(tot["sat"], n_sat)[2], by_either=share(tot["sat"], n_sat)[3]),
        seconds=round(time.time() - t0, 1),
    )
    io.save_json(seq.root / "recover.json", summary)
    print(f"{seq.root.name}: {n_ref} reference frames, {n_hl} highlight pixels ({n_sat} of them saturated in L0); recoverable by a change of viewpoint "
          f"{100 * share(tot['hl'], n_hl)[0]:.1f} % (under L0 alone {100 * share(tot['hl'], n_hl)[1]:.1f} %), by a change of light at the same pose "
          f"{100 * share(tot['hl'], n_hl)[2]:.1f} %, by either {100 * share(tot['hl'], n_hl)[3]:.1f} %  ({summary['seconds']} s)")


if __name__ == "__main__":
    main()
