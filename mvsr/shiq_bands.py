"""Where outside the highlights is the error?  SHIQ validation half, the R1_geo prediction and the saved JSHDR
predictions (/root/jshdr/out/shiq), squared error per distance band from the highlight mask T:

    inside T (+2 px) | 3-5 px | 6-10 px | 11-20 px | farther than 20 px

and the error against the specular layer: how much of the ground-truth specular S lies outside the mask.
Read-only.    python -I -u shiq_bands.py <checkpoint>
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent / "光强响应学习实验_v1", Path("/mnt/g/SpecularReflectionRemoving/mvbrdf_shr")):
    sys.path.insert(0, str(folder))

from mvbrdf_shr.data import SHIQAdapter, collate_batch  # noqa: E402
from shiq_push import build  # noqa: E402
import argparse  # noqa: E402

SHIQ = Path("/mnt/g/SpecularReflectionRemoving/data/raw/SHIQ_extracted")
JSHDR = Path("/root/jshdr/out/shiq")


def main():
    torch.set_num_threads(4)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.2, 0)
    args = argparse.Namespace(init=sys.argv[1], out_form="residual", sat_mask=False, sat_level=0.99)
    model = build(args, device).eval()
    data = SHIQAdapter(SHIQ, 200, "val", augment=False)
    bands = ("in (+2 px)", "3-5 px", "6-10 px", "11-20 px", "> 20 px")
    sums, pixels, spec_out = {}, None, torch.zeros(2, device=device, dtype=torch.float64)
    names = ("input", "R1_geo", "JSHDR")

    def add(name, p, d, sel):
        for band, s in zip(bands, sel):
            key = (name, band)
            acc = sums.setdefault(key, torch.zeros(2, device=device, dtype=torch.float64))
            acc[0] += ((p - d).square() * s).sum().double()
            acc[1] += (s.sum() * 3).double()

    with torch.inference_mode():
        pos = 0
        for b in DataLoader(data, batch_size=16, num_workers=6, collate_fn=collate_batch):
            a, d, t = b.image.to(device), b.image_clean.to(device), b.mask_gt.to(device)
            m = [F.max_pool2d(t, k, 1, k // 2).clamp(0, 1) for k in (5, 11, 21, 41)]
            sel = [m[0], m[1] - m[0], m[2] - m[1], m[3] - m[2], 1 - m[3]]
            j = torch.stack([torch.from_numpy(np.asarray(Image.open(JSHDR / f"D_{data.pairs[pos + k][0].name}").convert("RGB")).copy())
                             .permute(2, 0, 1) for k in range(a.shape[0])]).float().to(device) / 255
            pos += a.shape[0]
            if pixels is None:
                pixels = [s.sum().double() for s in sel]
            else:
                pixels = [p_ + s.sum().double() for p_, s in zip(pixels, sel)]
            p = model(a, use_refine=True, detach_physics=True)["pred"].float().clamp(0, 1)
            add("input", a, d, sel)
            add("R1_geo", p, d, sel)
            add("JSHDR", j, d, sel)
            spec_out[0] += (b.specular_gt.to(device).sum(1, keepdim=True) * (1 - m[0])).sum().double()
            spec_out[1] += b.specular_gt.to(device).sum(1, keepdim=True).sum().double()
    total_px = sum(pixels)
    print("share of pixels per band:", " | ".join(f"{b} {100 * p_ / total_px:.1f}%" for b, p_ in zip(bands, pixels)))
    print(f"share of the ground-truth specular S that lies outside T (+2 px): {100 * spec_out[0] / spec_out[1]:.1f}%")
    print(f"\n{'method':<8}" + "".join(f"{b:>16}" for b in bands) + f"{'outside total':>16}")
    for name in names:
        cells, e_out, n_out = [], 0.0, 0.0
        for i, band in enumerate(bands):
            e, n = sums[(name, band)].cpu().tolist()
            cells.append(f"{10 * np.log10(n / max(e, 1e-12)):6.2f} dB {100 * e / sum(sums[(name, bb)][0].item() for bb in bands):4.1f}%")
            if i:
                e_out += e; n_out += n
        print(f"{name:<8}" + "".join(f"{c:>16}" for c in cells) + f"{10 * np.log10(n_out / e_out):9.2f} dB     ")
    print("(each cell: PSNR of the band | share of the method's total squared error)")


if __name__ == "__main__":
    main()
