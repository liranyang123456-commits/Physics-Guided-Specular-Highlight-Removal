"""What would crossed polarisation give, and what is left for the model?  A probe on data_v1 (L0) that renders nothing new.

A polariser over the lamp and an analyser over the camera, crossed.  The specular reflection of a dielectric keeps the
polarisation of the light, the diffuse reflection does not: so the analyser blocks the specular and keeps half of the
diffuse - the highlight-free image at one stop less light.  With the exposure doubled the signal is the ground truth's,
with twice the shot noise.  This does not need the light to be off-axis.  The incidence on the microfacets that mirror
the light into the camera is half the angle between light and view: for the coaxial light it is zero, for a ring light
3-14 degrees off the axis it is 1.5-7 degrees, where the two Fresnel components differ by about a thousandth - so the
orientation of the polariser does not matter either (at the worst orientation, 45 degrees, about a hundredth of a per
cent of the specular leaks).  A single polariser, over the lamp or over the camera, leaves the ratio of specular to
diffuse unchanged there: that is what the Q brackets of v2 show, and why they sit on lamps far off the axis, where one
component alone dies out.

Real tissue depolarises part of its highlight (it comes from below the surface).  `rho` is the polarised share of the
specular; the crossed frame keeps the rest.  The same frames are also passed through the single-image models, to see
what is left for them.

    python -I -u crossed_probe.py [split=val] [step=8] [mem=0.1] [--crops]
    --crops: the object-centred evaluation windows of simlib.eval_crops (200 px) instead of the whole frames, the size
    the single-image models are trained on (实验记录 §10.1: on whole frames they darken the image).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "光强响应学习实验_v1"))
import simlib as S  # noqa: E402
import lrc_train as lrc  # noqa: E402

SHOT, READ = 0.001, 0.0015  # mvds.sensor.SensorConfig
RHOS = (1.0, 0.9, 0.75, 0.5)
MODELS = {"R1_geo": "/mnt/g/Physics-Guided-Specular-Highlight-Removal/05_投稿后延伸/光强响应学习实验_v1/outputs/R1_geo/best.pt",
          "M2_mix": "/mnt/g/Physics-Guided-Specular-Highlight-Removal/05_投稿后延伸/多视图蒸馏实验_v1/outputs/M2_mix/best.pt"}


def srgb(t):
    return torch.where(t <= 0.0031308, 12.92 * t, 1.055 * t.clamp(min=0).pow(1 / 2.4) - 0.055)


def to8(x):
    return (srgb(x.clamp(0, 1)) * 255 + 0.5).byte().float() / 255


def load(seq, k):
    """The stored image (the input itself), the linear display values (white balance, exposure, vignetting applied) of
    the radiance and of its specular-free version, the highlight mask and the object mask."""
    cam = seq.gain("L0").reshape(3, 1, 1) * seq.exposure(k, "L0") * seq.vig()[None]
    x = S.io.load(seq.root / f"hdr/L0/{k:06d}.nds")["hdr"].astype(np.float32) * cam
    g = S.io.load(seq.root / f"diffuse/L0/{k:06d}.nds")["diffuse"].astype(np.float32) * cam
    hl = S.io.load_png(seq.root / f"mask/L0/{k:06d}.png")[..., 0] > 127
    return S.io.load_png(seq.root / f"rgb/L0/{k:06d}.png"), x.astype(np.float32), g.astype(np.float32), hl, S.io.load(seq.root / f"gbuf/{k:06d}.nds")["depth"][0] > 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val")
    p.add_argument("--step", type=int, default=8)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--mem-fraction", type=float, default=0.1)
    p.add_argument("--crops", action="store_true", help="the object-centred evaluation windows (simlib.eval_crops) instead of the whole frames")
    p.add_argument("--min-obj", type=float, default=0.25, help="of the crops: the minimum fraction of object pixels")
    p.add_argument("--frames", type=int, default=0, help="stop after this many frames (a smoke test; the output file gets _test)")
    p.add_argument("--cpu", action="store_true", help="run on the CPU (smoke tests only)")
    a = p.parse_args()
    device = torch.device("cpu" if a.cpu else "cuda")
    if not a.cpu:
        torch.cuda.set_per_process_memory_fraction(a.mem_fraction, 0)
    torch.set_num_threads(8 if a.cpu else 4)
    models = {name: lrc.build_model(argparse.Namespace(init=ck), device).eval() for name, ck in MODELS.items()}
    gen = torch.Generator(device=device).manual_seed(0)
    captures = ["input", "one stop less light, no polariser", *[f"crossed, polarised share of the specular {r:g}" for r in RHOS]]
    rows = captures + [f"{m} on {c}" for c in captures for m in models]
    per = {n: dict(all=[], **{"in": []}, out=[]) for n in rows}
    clipped, obj_px = {n: 0 for n in captures}, 0
    t0 = time.time()
    with torch.no_grad():
        for seq_name in S.sequences(a.split):
            seq = S.Seq(a.split, seq_name)
            _, fc = S.crops(a.split, seq_name, "L0", (200,), a.min_obj, 10) if a.crops else (None, None)  # crops() returns (Seq, FrameCrops)
            ks = [k for k in range(0, len(seq), a.step) if fc is None or k in fc.frames]
            if a.frames:
                ks = ks[:a.frames - len(per["input"]["all"])]
            for start in range(0, len(ks), a.batch):
                items = [load(seq, k) for k in ks[start:start + a.batch]]
                if fc:  # cut to the evaluation window (all 200 px); rgb is (H, W, 3), x and g (3, H, W), hl and obj (H, W)
                    wins = [fc.best(k) for k in ks[start:start + a.batch]]

                    def cut(t, win):
                        _, top, left = win
                        return t[top:top + 200, left:left + 200] if t.shape[-1] == 3 else t[..., top:top + 200, left:left + 200]

                    items = [tuple(cut(t, w) for t in it) for it, w in zip(items, wins)]  # every array of a frame cut to its window
                stored = torch.from_numpy(np.stack([i[0] for i in items])).permute(0, 3, 1, 2).float().div(255).to(device)
                x = torch.from_numpy(np.stack([i[1] for i in items])).to(device)
                g = torch.from_numpy(np.stack([i[2] for i in items])).to(device)
                hl = torch.from_numpy(np.stack([i[3] for i in items]))[:, None].to(device)
                obj = torch.from_numpy(np.stack([i[4] for i in items]))[:, None].to(device)
                valid = obj & (g.amax(1, keepdim=True) < 0.995)  # where the specular-free image itself does not clip
                gt = to8(g)
                half_light = lambda y: (2 * y.clamp(min=0) * SHOT + READ**2).sqrt()  # noqa: E731  the same signal from half the photons
                shots = {"one stop less light, no polariser": x + half_light(x) * torch.randn(x.shape, generator=gen, device=device)}
                for r in RHOS:
                    y = g + (1 - r) * (x - g)
                    shots[f"crossed, polarised share of the specular {r:g}"] = y + half_light(y) * torch.randn(y.shape, generator=gen, device=device)
                preds = {"input": stored}
                for c, s in shots.items():
                    preds[c] = to8(s)
                for c, img in list(preds.items()):
                    clipped[c] += int((obj & (img.amax(1, keepdim=True) >= 0.995)).sum())
                    for m, model in models.items():
                        preds[f"{m} on {c}"] = model(img, use_refine=True, detach_physics=True)["pred"].clamp(0, 1)
                for n, img in preds.items():
                    err = (img - gt).square().sum(1, keepdim=True)
                    for key, m in (("all", valid), ("in", valid & hl), ("out", valid & ~hl)):
                        e, c = (err * m).flatten(1).sum(1), 3 * m.flatten(1).sum(1)
                        per[n][key] += [float(v) for v in (-10 * (e / c.clamp(min=1)).clamp(min=1e-12).log10())[c > 0]]
                obj_px += int(obj.sum())
            print(f"{seq_name}: {time.time() - t0:.0f}s", flush=True)
            if a.frames and len(per["input"]["all"]) >= a.frames:
                break

    res = {n: {key: float(np.mean(v)) for key, v in per[n].items()} for n in rows}
    what = "object-centred crops, 200 px" if a.crops else "whole frames, 512 px"
    print(f"\n{a.split}, every {a.step}th frame, {len(per['input']['all'])} {what}: PSNR over the object pixels (mean over frames)")
    print(f"{'capture':<48}{'whole':>8}{'in the mask':>13}{'outside':>9}{'clipped':>9}")
    for c in captures:
        print(f"{c:<48}{res[c]['all']:>8.2f}{res[c]['in']:>13.2f}{res[c]['out']:>9.2f}{100 * clipped[c] / max(obj_px, 1):>8.2f}%")
    print(f"\nthe same frames through the single-image models: whole (in the mask)")
    print(f"{'capture':<48}" + "".join(f"{m:>22}" for m in models))
    for c in captures:
        print(f"{c:<48}" + "".join(f"{res[f'{m} on {c}']['all']:>13.2f} ({res[f'{m} on {c}']['in']:>5.2f})" for m in models))
    out = HERE / "results" / f"crossed_probe_{a.split}{'_crops' if a.crops else ''}{'_test' if a.frames else ''}.json"
    out.write_text(json.dumps(dict(split=a.split, step=a.step, crops=a.crops, rows=res, clipped=clipped, object_pixels=obj_px), indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
