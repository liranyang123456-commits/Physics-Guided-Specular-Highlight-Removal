"""What does the light intensity do to the single-image model?  A probe on data_v1 (L0) that renders nothing new.

The HDR radiance of a frame is stored unclipped, so a brighter or a dimmer light at the same exposure is a scaling of
it: the image becomes srgb(clip(alpha * x)) with the sensor's noise, the specular-free image the same scaling of the
diffuse lobe.  Nothing else changes: the ratio of specular to diffuse does not depend on the intensity, so a highlight
that hides the texture keeps hiding it; only the clipping (and the signal-to-noise ratio) changes.  With the dataset's
auto-exposure the intensity would be invisible altogether.

Per alpha: the share of object pixels clipped in the input, the share whose specular-free image is itself clipped
(excluded from the metric), and the PSNR of the input and of the single-image models on the remaining object pixels.

    python -I -u intensity_probe.py [split=val] [step=8] [mem=0.1]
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

ALPHAS = (0.25, 0.5, 1.0, 2.0, 4.0)
MODELS = {"R1_geo": "/mnt/g/Physics-Guided-Specular-Highlight-Removal/05_投稿后延伸/光强响应学习实验_v1/outputs/R1_geo/best.pt",
          "M2_mix": "/mnt/g/Physics-Guided-Specular-Highlight-Removal/05_投稿后延伸/多视图蒸馏实验_v1/outputs/M2_mix/best.pt"}
SHOT, READ = 0.001, 0.0015  # mvds.sensor.SensorConfig


def srgb(t):
    return torch.where(t <= 0.0031308, 12.92 * t, 1.055 * t.clamp(min=0).pow(1 / 2.4) - 0.055)


def load(seq, k):
    """Linear display values (white balance, exposure, vignetting applied) of the image and of its specular-free version."""
    cam = seq.gain("L0").reshape(3, 1, 1) * seq.exposure(k, "L0") * seq.vig()[None]
    x = S.io.load(seq.root / f"hdr/L0/{k:06d}.nds")["hdr"].astype(np.float32) * cam
    g = S.io.load(seq.root / f"diffuse/L0/{k:06d}.nds")["diffuse"].astype(np.float32) * cam
    return x.astype(np.float32), g.astype(np.float32), S.io.load(seq.root / f"gbuf/{k:06d}.nds")["depth"][0] > 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val")
    p.add_argument("--step", type=int, default=8)
    p.add_argument("--alphas", default=",".join(str(a) for a in ALPHAS))
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--mem-fraction", type=float, default=0.1)
    a = p.parse_args()
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(a.mem_fraction, 0)
    torch.set_num_threads(4)
    alphas = [float(x) for x in a.alphas.split(",")]
    models = {name: lrc.build_model(argparse.Namespace(init=ck), device).eval() for name, ck in MODELS.items()}
    gen = torch.Generator(device=device).manual_seed(0)
    names = ["input", *models]
    acc = {al: dict(obj=0, clip_in=0, clip_gt=0, mse={n: 0.0 for n in names}, frames={n: [] for n in names}) for al in alphas}
    t0 = time.time()
    with torch.no_grad():
        for seq_name in S.sequences(a.split):
            seq = S.Seq(a.split, seq_name)
            ks = list(range(0, len(seq), a.step))
            for start in range(0, len(ks), a.batch):
                items = [load(seq, k) for k in ks[start:start + a.batch]]
                x = torch.from_numpy(np.stack([i[0] for i in items])).to(device)
                g = torch.from_numpy(np.stack([i[1] for i in items])).to(device)
                obj = torch.from_numpy(np.stack([i[2] for i in items]))[:, None].to(device)
                for al in alphas:
                    xa = x * al
                    noise = (xa.clamp(min=0) * SHOT + READ**2).sqrt()
                    inp = ((srgb((xa + noise * torch.randn(xa.shape, generator=gen, device=device)).clamp(0, 1)) * 255 + 0.5).byte().float() / 255)
                    gt = srgb((g * al).clamp(0, 1))
                    valid, clip_in = obj & ((g * al).amax(1, keepdim=True) < 0.995), obj & (inp.amax(1, keepdim=True) >= 0.995)
                    preds = {"input": inp}
                    for name, model in models.items():
                        preds[name] = model(inp, use_refine=True, detach_physics=True)["pred"].clamp(0, 1)
                    d = acc[al]
                    d["obj"] += int(obj.sum()); d["clip_in"] += int(clip_in.sum()); d["clip_gt"] += int((obj & ~valid).sum())
                    for name in names:
                        mse = ((preds[name] - gt) ** 2).sum(1, keepdim=True) * valid
                        n = 3 * valid.flatten(1).sum(1)
                        d["mse"][name] += float(mse.sum())
                        d["frames"][name] += [float(v) for v in (-10 * (mse.flatten(1).sum(1) / n.clamp(min=1)).clamp(min=1e-12).log10())]
            print(f"{seq_name}: {time.time() - t0:.0f}s", flush=True)
    db = lambda e, n: 10 * np.log10(max(n, 1) / max(e, 1e-12))  # noqa: E731
    print(f"\n{a.split}, {len(acc[alphas[0]]['frames']['input'])} frames: light intensity x alpha at a fixed exposure")
    print(f"{'alpha':>6}{'input clipped':>15}{'GT clipped (excluded)':>23}{'frames':>8}" + "".join(f"{n + ' per frame':>20}{'pooled':>9}" for n in names))
    for al in alphas:
        d, n3 = acc[al], 3 * (d["obj"] - d["clip_gt"])
        print(f"{al:>6.2f}{100 * d['clip_in'] / d['obj']:>14.2f}%{100 * d['clip_gt'] / d['obj']:>22.2f}%{len(d['frames']['input']):>8}"
              + "".join(f"{np.mean(d['frames'][n]):>20.3f}{db(d['mse'][n], n3):>9.3f}" for n in names))
    (HERE / "results" / f"intensity_probe_{a.split}.json").write_text(json.dumps(
        {"split": a.split, "step": a.step, "alphas": alphas,
         "rows": {str(al): dict(obj=d["obj"], clip_in=d["clip_in"], clip_gt=d["clip_gt"], per_frame={n: float(np.mean(f)) for n, f in d["frames"].items()},
                                pooled={n: db(d["mse"][n], 3 * (d["obj"] - d["clip_gt"])) for n in names}) for al, d in acc.items()}},
        indent=1), encoding="utf-8")
    print("wrote results/intensity_probe_" + a.split + ".json")


if __name__ == "__main__":
    main()
