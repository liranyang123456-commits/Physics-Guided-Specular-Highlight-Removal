"""Why is the single-image model below the input on the simulated frames?  Anatomy of its error outside the highlights.

On the validation frames (L0, 512 px) the model's error outside the highlight mask (+2 px) is split into: a per-frame
colour bias (the mean difference per channel), a radial profile (vignetting-like), a low-pass part (blur sigma 6:
colour and shading) and what is left (texture and noise).  The input's error against the noise-free ground truth is
shown alike.

    python -I -u sim_bias.py --model CKPT --name N [--split val] [--step 16] [--mem-fraction 0.3]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "光强响应学习实验_v1"))
import simlib as S  # noqa: E402
import lrc_train as lrc  # noqa: E402


def blur(x, s=6):
    r = int(3 * s)
    k = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32, device=x.device) ** 2 / (2 * s * s))
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, r, r), mode="reflect"), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
    return F.conv2d(x, k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--step", type=int, default=16)
    p.add_argument("--mem-fraction", type=float, default=0.3)
    a = p.parse_args()
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(a.mem_fraction, 0)
    torch.set_num_threads(4)
    model = lrc.build_model(argparse.Namespace(init=a.model), device).eval()
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, S.RES, device=device), torch.linspace(-1, 1, S.RES, device=device), indexing="ij")
    ring = (torch.sqrt((yy.square() + xx.square()) / 2) * 5).long().clamp(max=4).flatten()  # five rings, centre to corner
    keys = ("input", "pred", "pred_debiased", "pred_lowpass", "pred_highpass", "input_highpass", "change")
    err = {k: 0.0 for k in keys}
    hl_err = {"input": 0.0, "pred": 0.0}
    n = hl_n = frames = 0
    bias = torch.zeros(3, device=device)
    radial, radial_n = torch.zeros(5, 3, device=device), torch.zeros(5, device=device)
    t0 = time.time()
    with torch.no_grad():
        for seq_name in S.sequences(a.split):
            seq = S.Seq(a.split, seq_name)
            for k in range(0, len(seq), a.step):
                rgb, gt, hl, obj = S.load_frame(seq, k, "L0")
                inp = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255)[None].to(device)
                target = torch.from_numpy(gt).permute(2, 0, 1).float().div(255)[None].to(device)
                hl = torch.from_numpy(hl)[None, None].to(device)
                obj = torch.from_numpy(obj)[None, None].to(device)
                pred = model(inp, use_refine=True, detach_physics=True)["pred"].clamp(0, 1)
                outside = obj & ~(F.max_pool2d(hl.float(), 5, 1, 2) > 0)
                m = outside  # (1, 1, H, W): one value for the three channels
                b = ((pred - target) * m).sum((0, 2, 3)) / m.sum()  # mean difference per channel
                bias += b
                sel = m.flatten()
                radial.index_add_(0, ring[sel], (pred - target).permute(0, 2, 3, 1).reshape(-1, 3)[sel])
                radial_n.index_add_(0, ring[sel], torch.ones(int(sel.sum()), device=device))
                pl, tl, il = blur(pred), blur(target), blur(inp)
                terms = dict(input=inp - target, pred=pred - target, pred_debiased=pred - b[None, :, None, None] - target,
                             pred_lowpass=pl - tl, pred_highpass=(pred - pl) - (target - tl), input_highpass=(inp - il) - (target - tl),
                             change=pred - inp)
                for name, t in terms.items():
                    err[name] += float((t.square() * m).sum())
                n += 3 * int(outside.sum())
                hm = obj & hl
                hl_err["input"] += float(((inp - target).square() * hm).sum()); hl_err["pred"] += float(((pred - target).square() * hm).sum())
                hl_n += 3 * int(hm.sum())
                frames += 1
            print(f"{seq_name}: {time.time() - t0:.0f}s", flush=True)
    db = lambda e, c: 10 * np.log10(max(c, 1) / max(e, 1e-12))  # noqa: E731
    prof = radial / radial_n[:, None].clamp(min=1)
    print(f"\n{a.name} on {a.split} L0, {frames} frames: outside the highlight mask (+2 px), {n / 3 / 1e6:.2f} M pixels")
    for name in keys:
        print(f"  {name:<16}{db(err[name], n):>8.3f} dB")
    print(f"  inside the mask ({hl_n / 3 / 1e3:.0f} k pixels): input {db(hl_err['input'], hl_n):.3f} dB, {a.name} {db(hl_err['pred'], hl_n):.3f} dB")
    print("  mean difference (model - truth) per channel outside the mask: " + " ".join(f"{v:+.4f}" for v in (bias / frames).tolist()))
    print("  radial profile of the mean difference (centre to corner), one RGB row per ring:")
    for i in range(5):
        print(f"    ring {i}: " + " ".join(f"{v:+.4f}" for v in prof[i].tolist()))
    (HERE / "results" / f"sim_bias_{a.split}_{a.name}.json").write_text(json.dumps(
        {"model": a.model, "split": a.split, "step": a.step, "frames": frames, "n": n, "psnr": {k: db(v, n) for k, v in err.items()},
         "in_mask": {k: db(v, hl_n) for k, v in hl_err.items()}, "bias_rgb": (bias / frames).tolist(), "radial": prof.tolist()}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
