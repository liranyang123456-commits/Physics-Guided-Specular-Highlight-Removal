"""Track A stage 2: per-vertex specular parameters (GGX roughness, specular weight) from multi-view, multi-light observations.

Analysis by synthesis with the dataset's own shading model.  For every fit frame the candidate pixels are those where
the observation exceeds the diffuse radiance by 2 % (specular seen), or where a wide lobe would be visible, and the
gradient of the stored pixel towards the two parameters is exact: the pixel is shaded as the data stores it (centre
sample, or the mean over the 7 x 7 footprint samples where the lobe may be under-resolved), and roughness and specular
weight are interpolated per sample from the three corners of the triangle with the rasterised barycentrics.

  loss   mean over candidate pixels and channels of |predicted - observed| / max(observed specular, 10 % of the
         diffuse): the relative error where specular is seen, and a penalty on any predicted lobe where none was seen
  start  uniform roughness 0.3 (wide lobes: a lobe that is too narrow gives no gradient where the observation lies)
  frames every ``--every``-th of each variant; Adam on logits, one random frame per step

Evaluated on held-out frames that take no part in the fit: the full radiance re-rendered from the estimated materials
against the stored HDR, in linear units and through the simulated camera, next to the diffuse-only image, the constant
start and the true materials; and the roughness / specular-weight error on the vertices with observed specular.

The pixel model (centre sample or footprint mean) is decided without the ground truth: the union over a grid of
roughness values of the renderer's own criterion, a superset of the pixels the data averages.

Run (WSL, after ``source env.sh``):
  python -I -u spec_fit.py <sequence dir> [--albedo gt|est] [--every 16] [--steps 6000] [--cap 6000]
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "多视图内窥镜数据集_v1"))  # the generator package (read-only import)
from mvds import io, light, render, sensor  # noqa: E402
from mvds.reader import Sequence  # noqa: E402

REGIONS = ("dry", "normal", "wet", "fluid")
SS = render.SS
R_MIN, R_MAX = 0.05, 0.6
S_MIN, S_MAX = 0.3, 1.2
INIT_ROUGH, INIT_SPEC = 0.3, 0.7
FLAG_ROUGHNESS = (0.05, 0.1, 0.2, 0.35, R_MAX)


def grid_attr(vert, faces, face_idx, bary):
    """Per-sample interpolated vertex attribute on a rasterised grid: vert (V, C) -> (C, h, w), vert (V,) -> (1, h, w)."""
    x = vert[faces[face_idx.clamp(min=0)]]  # (h, w, 3, C) or (h, w, 3)
    return torch.einsum("bhw,hwbc->chw", bary, x) if x.dim() == 4 else (bary * x.permute(2, 0, 1)).sum(0, keepdim=True)


def sample_attr(vert, tri, bary):
    """The same for a bundle of samples: tri (N, 3) vertex indices, bary (3, N) -> (C, N) or (1, N)."""
    x = vert[tri]
    return torch.einsum("bn,nbc->cn", bary, x) if x.dim() == 3 else (bary * x.t()).sum(0, keepdim=True)


def pixel_image(gb, fine, lights, flags, w):
    """Diffuse and specular of every pixel as the data stores it: centre samples, footprint means where ``flags``."""
    d, s = render.shade_set(gb, lights, batched=False)
    idx = flags.reshape(-1).nonzero().squeeze(1)
    if idx.numel():
        sub = render.sample_blocks(fine, w, SS, idx)
        dd, ss = render.shade_set(sub, lights, batched=False)
        d[:, idx // w, idx % w] = render.block_mean(dd, sub["hit"], SS)
        s[:, idx // w, idx % w] = render.block_mean(ss, sub["hit"], SS)
    return d, s


def bundle(fine, w, pix, full):
    """Geometry of the centre samples of pixels ``pix`` (flattened), or of all their ss x ss samples (``full``)."""
    if full:
        ar = torch.arange(SS, device=pix.device)
        rows = ((pix // w)[:, None, None] * SS + ar[None, :, None]).expand(-1, SS, SS).reshape(-1)
        cols = ((pix % w)[:, None, None] * SS + ar[None, None, :]).expand(-1, SS, SS).reshape(-1)
    else:
        rows, cols = (pix // w) * SS + SS // 2, (pix % w) * SS + SS // 2
    out = {key: fine[key][:, rows, cols].reshape(fine[key].shape[0], -1) for key in ("pos", "normal", "view", "bary")}
    out["face"], out["hit"] = fine["face"][rows, cols], fine["hit"][rows, cols]
    return out


def with_material(b, albedo, rough, spec, r):
    """A shading bundle of ``b``'s geometry with per-sample materials interpolated from vertex values."""
    tri = r.faces[b["face"]]
    g = {key: b[key][:, None] for key in ("pos", "normal", "view")}
    g["albedo"] = sample_attr(albedo, tri, b["bary"])[:, None]  # (3, 1, N): a (3, N) tensor would broadcast against (3, 1, N)
    g["roughness"], g["specular"] = sample_attr(rough, tri, b["bary"])[:, None], sample_attr(spec, tri, b["bary"])[:, None]
    g["metalness"], g["hit"] = torch.zeros_like(g["roughness"]), b["hit"][None]
    return g


def frame_data(r, seq, k, v, albedo, cap, dev):
    """Everything the fit needs from frame k under light v (cached on the CPU except the light set)."""
    K = torch.tensor(seq.K, dtype=torch.float32, device=dev)
    gb, fine = r.frame(seq.c2w(k).to(dev), K, *seq.res)
    w = seq.res[1]
    lights = render.LightSet([light.Light(**d) for d in seq.light(k, v)], dev)
    flags = torch.zeros(gb["hit"].shape, dtype=torch.bool, device=dev)
    for rho in FLAG_ROUGHNESS:
        flags |= render.footprint_pixels(dict(gb, roughness=torch.full_like(gb["roughness"], rho), specular=torch.full_like(gb["specular"], INIT_SPEC)), lights)
    flags &= gb["hit"]
    fine_a, gb_a = grid_attr(albedo, r.faces, fine["face"], fine["bary"]), grid_attr(albedo, r.faces, gb["face"], gb["bary"])

    def grids(rough, spec):  # fine / coarse G-buffers with the estimated albedo and a uniform material
        return (dict(fine, albedo=fine_a, roughness=torch.full_like(fine["roughness"], rough), specular=torch.full_like(fine["specular"], spec)),
                dict(gb, albedo=gb_a, roughness=torch.full_like(gb["roughness"], rough), specular=torch.full_like(gb["specular"], spec)))

    f, g = grids(INIT_ROUGH, 0.0)
    d0, _ = pixel_image(g, f, lights, flags, w)  # diffuse only
    f, g = grids(INIT_ROUGH, INIT_SPEC)
    _, s_init = pixel_image(g, f, lights, flags, w)  # the lobes of the wide start
    del f, g, fine_a, gb_a
    obs = torch.from_numpy(seq.hdr(k, v)).to(dev)
    scale = d0.amax(0, keepdim=True).clamp(min=1e-12)
    excess = (obs - d0).amax(0, keepdim=True)
    seen_spec = excess > 0.02 * scale
    cand = seen_spec | (s_init.amax(0, keepdim=True) > 0.02 * scale)
    cand = (F.max_pool2d(cand.float(), 5, 1, 2) > 0)[0] & gb["hit"]
    pix = cand.reshape(-1).nonzero().squeeze(1)
    pix = pix[torch.randperm(pix.numel(), device=dev)[:cap]]
    un, flagged = pix[~flags.reshape(-1)[pix]], pix[flags.reshape(-1)[pix]]
    order = torch.cat([un, flagged])
    c = bundle(fine, w, order, False)
    flat = lambda x: x.reshape(x.shape[0], -1)[:, order]  # noqa: E731  (the candidates, in the order [unflagged | flagged])
    out = dict(k=k, variant=v, n_u=int(un.numel()), n_f=int(flagged.numel()), n_cand=int(cand.sum()), n_spec=int(seen_spec.sum()), lights=lights,
               obs=flat(obs).cpu(), spec=flat(seen_spec)[0].cpu(), wt=(1 / torch.maximum(flat(excess).clamp(min=0), 0.1 * flat(scale))).cpu())
    out["c"] = {key: val.cpu() for key, val in c.items()}
    out["f"] = {key: val.cpu() for key, val in bundle(fine, w, flagged, True).items()} if flagged.numel() else None
    return out


def predict(fr, rough, spec, albedo, r, dev):
    """Stored-pixel radiance of the candidate pixels of a cached frame, in the order [unflagged | flagged]."""
    c = {key: val.to(dev) for key, val in fr["c"].items()}
    d_c, s_c = (x[:, 0] for x in render.shade_set(with_material(c, albedo, rough, spec, r), fr["lights"], batched=False))
    if fr["f"] is None:
        return d_c + s_c
    f = {key: val.to(dev) for key, val in fr["f"].items()}
    d_f, s_f = render.shade_set(with_material(f, albedo, rough, spec, r), fr["lights"], batched=False)  # (3, 1, n pixels x SS x SS)
    h = f["hit"].float().reshape(-1, SS * SS)
    mean = lambda x: (x.reshape(3, -1, SS * SS) * h).sum(-1) / h.sum(-1).clamp(min=1)  # noqa: E731
    return torch.cat([d_c[:, :fr["n_u"]] + s_c[:, :fr["n_u"]], mean(d_f) + mean(s_f)], 1)


def weighted_error(frames, rough, spec, albedo, r, dev):
    """The fit's loss over all candidate pixels of all frames."""
    tot, n = 0.0, 0
    for fr in frames:
        obs, wt = fr["obs"].to(dev), fr["wt"].to(dev)
        tot += float((torch.sqrt((predict(fr, rough, spec, albedo, r, dev) - obs).square() + 1e-10) * wt[None]).sum())
        n += obs.shape[1] * 3
    return tot / max(n, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("root")
    p.add_argument("--variants", default="L0,L2r,L5")
    p.add_argument("--albedo", choices=("gt", "est"), default="gt", help="true albedo, or the estimate of albedo_solve.py (albedo_est.npy)")
    p.add_argument("--every", type=int, default=16, help="fit frames: every n-th of the sequence, per variant")
    p.add_argument("--holdout", type=int, nargs=2, default=(8, 16), help="held-out frames: first index, then every n-th")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--lr", type=float, default=0.15)
    p.add_argument("--cap", type=int, default=6000, help="candidate pixels kept per frame (before splitting flagged / not)")
    p.add_argument("--init", nargs=2, type=float, default=(INIT_ROUGH, INIT_SPEC))
    p.add_argument("--spec-prior", type=float, default=0.0, help="weight of a prior keeping the specular weight near 0.7 (tissue IOR 1.4) on the vertices with observed specular")
    p.add_argument("--tag", default="", help="names the output files: spec_fit_<tag>_<albedo>.json / .npy")
    p.add_argument("--mem-fraction", type=float, default=0.2)
    a = p.parse_args()
    t0 = time.time()
    dev = torch.device("cuda")
    torch.manual_seed(0)
    seq = Sequence(a.root)
    mesh = seq.mesh()
    sc = seq.scene()
    r = render.MeshRenderer(sc, dev, a.mem_fraction)
    n = len(seq)
    variants = a.variants.split(",")
    albedo = torch.from_numpy(mesh["albedo"] if a.albedo == "gt" else np.load(Path(a.root) / "albedo_est.npy")).to(dev)
    gt_rough, gt_spec = torch.from_numpy(mesh["roughness"][:, 0]).to(dev), torch.from_numpy(mesh["specular"][:, 0]).to(dev)
    region = torch.from_numpy(mesh["region"]).to(dev)
    fit = [(k, v) for v in variants for k in range(0, n, a.every)]
    frames = []
    for i, (k, v) in enumerate(fit):
        frames.append(frame_data(r, seq, k, v, albedo, a.cap, dev))
        if (i + 1) % 16 == 0:
            print(f"prepared {i + 1}/{len(fit)} frames ({time.time() - t0:.0f}s): per frame {np.mean([f['n_cand'] for f in frames[-16:]]):.0f} candidate pixels, "
                  f"{np.mean([f['n_spec'] for f in frames[-16:]]):.0f} with observed specular, {np.mean([f['n_u'] + f['n_f'] for f in frames[-16:]]):.0f} kept, "
                  f"{np.mean([f['n_f'] for f in frames[-16:]]):.0f} footprint-averaged", flush=True)
    frames = [fr for fr in frames if fr["obs"].shape[1] > 0]  # a frame without candidate pixels has no gradient
    seen, seen_spec = torch.zeros(len(gt_rough), dtype=torch.bool, device=dev), torch.zeros(len(gt_rough), dtype=torch.bool, device=dev)
    for fr in frames:
        faces = r.faces[fr["c"]["face"].to(dev)]
        seen.index_fill_(0, faces.reshape(-1).unique(), True)
        seen_spec.index_fill_(0, faces[fr["spec"].to(dev)].reshape(-1).unique(), True)
    print(f"{len(frames)} frames, {sum(fr['obs'].shape[1] for fr in frames)} candidate pixels; vertices in the candidates {int(seen.sum())}, "
          f"with observed specular {int(seen_spec.sum())} of {len(seen)}; albedo = {a.albedo}; {time.time() - t0:.0f}s", flush=True)

    logit = lambda x, lo, hi: float(np.log((x - lo) / (hi - x)))  # noqa: E731
    u = torch.full((len(gt_rough),), logit(a.init[0], R_MIN, R_MAX), device=dev, requires_grad=True)
    t = torch.full((len(gt_rough),), logit(a.init[1], S_MIN, S_MAX), device=dev, requires_grad=True)
    opt = torch.optim.Adam([u, t], lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=a.lr * 0.1)
    gen = torch.Generator(device=dev).manual_seed(0)
    rough0, spec0 = R_MIN + (R_MAX - R_MIN) * torch.sigmoid(u.detach()), S_MIN + (S_MAX - S_MIN) * torch.sigmoid(t.detach())

    def errors(rh, sp, mask):
        by_region = {name: float((rh[mask & (region == c)] - gt_rough[mask & (region == c)]).abs().mean()) if bool((mask & (region == c)).any()) else None
                     for c, name in enumerate(REGIONS)}
        return dict(n=int(mask.sum()), roughness_mae=float((rh[mask] - gt_rough[mask]).abs().mean()), roughness_bias=float((rh[mask] - gt_rough[mask]).mean()),
                    specular_mae=float((sp[mask] - gt_spec[mask]).abs().mean()), specular_bias=float((sp[mask] - gt_spec[mask]).mean()), roughness_mae_by_region=by_region)

    for step in range(a.steps):
        fr = frames[int(torch.randint(0, len(frames), (1,), generator=gen, device=dev))]
        rough, spec = R_MIN + (R_MAX - R_MIN) * torch.sigmoid(u), S_MIN + (S_MAX - S_MIN) * torch.sigmoid(t)
        pred = predict(fr, rough, spec, albedo, r, dev)
        loss = (torch.sqrt((pred - fr["obs"].to(dev)).square() + 1e-10) * fr["wt"].to(dev)[None]).sum() / (pred.shape[1] * 3)
        if a.spec_prior > 0:  # F0 and roughness trade off against each other on sub-pixel lobes; tissue fixes F0
            loss = loss + a.spec_prior * (spec[seen_spec] - 0.7).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % 1000 == 0 or step == a.steps - 1:
            with torch.no_grad():
                full = weighted_error(frames, rough, spec, albedo, r, dev)
                e = errors(rough, spec, seen_spec)
            print(f"  step {step + 1}: loss on one frame {float(loss):.4f}; over all frames {full:.4f} (constant start "
                  f"{weighted_error(frames, rough0, spec0, albedo, r, dev):.4f}); roughness MAE on vertices with observed specular {e['roughness_mae']:.4f}, "
                  f"specular weight {e['specular_mae']:.4f}; {time.time() - t0:.0f}s", flush=True)
    with torch.no_grad():
        rough, spec = (R_MIN + (R_MAX - R_MIN) * torch.sigmoid(u)).clamp(R_MIN, R_MAX), (S_MIN + (S_MAX - S_MIN) * torch.sigmoid(t)).clamp(S_MIN, S_MAX)
        np.save(Path(a.root) / f"spec_fit_{a.tag + '_' if a.tag else ''}{a.albedo}.npy", np.concatenate([rough[:, None].cpu().numpy(), spec[:, None].cpu().numpy()], 1).astype(np.float32))
        const_err, fit_err = errors(rough0, spec0, seen_spec), errors(rough, spec, seen_spec)

    # ---- held-out frames: the full radiance re-rendered from the estimated materials against the stored HDR
    hold = [(k, v) for v in variants for k in range(a.holdout[0], n, a.holdout[1])]
    assert not {k for k, _ in hold} & {k for k, _ in fit}, "held-out frames take no part in the fit"

    def renderer_with(rough_v, spec_v):
        s = replace(sc)
        s.albedo = np.ascontiguousarray(albedo.cpu().numpy(), dtype=np.float32)
        s.roughness, s.specular = np.ascontiguousarray(rough_v[:, None].cpu().numpy(), dtype=np.float32), np.ascontiguousarray(spec_v[:, None].cpu().numpy(), dtype=np.float32)
        return render.MeshRenderer(s, dev, a.mem_fraction)

    ones = torch.ones_like(gt_rough)
    renderers = dict(diffuse_only=renderer_with(ones * INIT_ROUGH, ones * 0.0), constant_guess=renderer_with(rough0, spec0),
                     fitted=renderer_with(rough, spec), true_materials=render.MeshRenderer(sc, dev, a.mem_fraction))
    sen = sensor.Sensor(sensor.SensorConfig(**seq.meta["sensor"]), seq.meta["light"]["colour"], 0, dev)
    vig = sen.vignette(*seq.res, dev)
    rows = []
    for i, (k, v) in enumerate(hold):
        K = torch.tensor(seq.K, dtype=torch.float32, device=dev)
        c2w = seq.c2w(k).to(dev)
        lights = render.LightSet([light.Light(**d) for d in seq.light(k, v)], dev)
        obj = r.frame(c2w, K, *seq.res)[0]["hit"]
        obs = torch.from_numpy(seq.hdr(k, v)).to(dev)
        cam = torch.from_numpy(seq.gain(v) * seq.exposure(k, v)).view(3, 1, 1).to(dev) * vig
        peak, seen_disp = float(obs.amax()), sensor.srgb(obs * cam).clamp(0, 1)
        row = dict(frame=k, variant=v, dist=seq.distance(k))
        for name, rr in renderers.items():
            g, f = rr.frame(c2w, K, *seq.res)
            pred = sum(rr.shade_image(f, g, lights))
            row[name] = dict(linear_psnr=float(10 * torch.log10(peak**2 / (pred - obs).square().sum(0)[obj].mean().clamp(min=1e-30))),
                             display_psnr=float(10 * torch.log10(1 / (sensor.srgb(pred * cam).clamp(0, 1) - seen_disp).square().sum(0)[obj].mean().clamp(min=1e-30))))
        rows.append(row)
        if (i + 1) % 24 == 0:
            print(f"held-out {i + 1}/{len(hold)} ({time.time() - t0:.0f}s)", flush=True)
    rep = dict(root=str(seq.root), albedo=a.albedo, fit_frames=len(fit), init=list(a.init), steps=a.steps, lr=a.lr,
               candidate_pixels=sum(fr["obs"].shape[1] for fr in frames), vertices_seen=int(seen.sum()), vertices_with_specular=int(seen_spec.sum()),
               constant=const_err, fitted=fit_err,
               holdout={v: {name: dict(linear_psnr=float(np.mean([x[name]["linear_psnr"] for x in rows if x["variant"] == v])),
                                       display_psnr=float(np.mean([x[name]["display_psnr"] for x in rows if x["variant"] == v])),
                                       worst_display_psnr=float(np.min([x[name]["display_psnr"] for x in rows if x["variant"] == v])))
                            for name in renderers} for v in variants},
               frames=rows, seconds=time.time() - t0)
    for name in renderers:
        print(f"{name:15s} " + " | ".join(f"{v}: linear {rep['holdout'][v][name]['linear_psnr']:.2f} dB, through the camera {rep['holdout'][v][name]['display_psnr']:.2f} dB"
                                        for v in variants))
    print(f"roughness MAE on the {int(seen_spec.sum())} vertices with observed specular: constant {const_err['roughness_mae']:.4f} -> fitted {fit_err['roughness_mae']:.4f} "
          f"(bias {fit_err['roughness_bias']:+.4f}; by region " + ", ".join(f"{k} {v:.4f}" for k, v in fit_err["roughness_mae_by_region"].items() if v is not None)
          + f"); specular weight {const_err['specular_mae']:.4f} -> {fit_err['specular_mae']:.4f} (bias {fit_err['specular_bias']:+.4f}); {time.time() - t0:.0f}s")
    print(f"SUMMARY {seq.root.name} albedo {a.albedo}: held-out full radiance through the camera, mean over {len(hold)} frames: "
          + ", ".join(f"{name} {np.mean([x[name]['display_psnr'] for x in rows]):.2f} dB" for name in renderers)
          + f"; roughness MAE {const_err['roughness_mae']:.3f} -> {fit_err['roughness_mae']:.3f}, specular {const_err['specular_mae']:.3f} -> {fit_err['specular_mae']:.3f}", flush=True)
    io.save_json(Path(a.root) / f"spec_fit_{a.tag + '_' if a.tag else ''}{a.albedo}.json", rep)


if __name__ == "__main__":
    main()
