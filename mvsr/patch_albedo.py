#!/usr/bin/env python3
"""Per-patch albedo from multi-view observations with known geometry and lighting. Read-only on the benchmark.

The weak row of the world-space track is the blind inverse rendering (albedo and BRDF unknown: 12.89 dB on the
held-out views of scene_0070). The diffuse pass does not depend on the specular BRDF at all, so it can be solved
directly: with geometry and lights known, the diffuse radiance of every patch is linear in its albedo,
    D_g(v) = albedo_g * k_g(v),   k_g(v) = (irradiance_g + E_v colour_v max(0, n_g . l_v)) / pi,
and the compositing weights w[g, p] of each patch are known from the geometry. Specular only adds light, so the
diffuse must lie at the LOWER envelope of the unclipped observations: an iteratively reweighted one-sided least
squares gives every patch's albedo (a "clean view" of the patch is used automatically wherever one exists).

Protocol of the project's strict holdout: fit on all views except [0, 4, 8], evaluate the diffuse pass on those.
Run inside WSL (physgen_shr env):
    python -I -u patch_albedo.py --scenes 70 71 72 [--tau 0.02]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJ = Path("/mnt/g/SpecularReflectionRemoving/mvbrdf_shr")
BENCH = PROJ / "data" / "world_benchmark_v2"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(HERE))

from mvbrdf_shr.metrics import psnr_torch, ssim_torch  # noqa: E402
from mvbrdf_shr.models.envlight import sh_to_irradiance  # noqa: E402
from mvbrdf_shr.world.scene import GaussianBRDFField, inverse_sigmoid  # noqa: E402
from patch_response import load_scene, png, splat  # noqa: E402

HOLDOUT = (0, 4, 8)
CLIP = 0.996      # an observed channel at or above this level carries no lower-bound information
SOLID = 0.5       # pixels with less total alpha are mostly background


def diffuse_basis(scene, light) -> torch.Tensor:
    """(N, 3) diffuse radiance of every patch for unit albedo (same terms as GaussianBRDFRenderer._shade_sh)."""
    n = scene.normals
    irr = sh_to_irradiance(n.T.unsqueeze(0).unsqueeze(-1), light.env_sh.unsqueeze(0))[0, :, :, 0].T
    ndl = (n * F.normalize(light.direction, dim=-1).view(1, 3)).sum(-1, keepdim=True).clamp(min=0)
    return (irr + light.color.view(1, 3) * light.intensity * ndl) / math.pi


def solve_albedo(obs, tau: float, ridge: float, rounds: int = 10) -> tuple[torch.Tensor, dict]:
    """Trimmed lower-envelope solve. obs: list of (weights (N, P), basis (N, 3), radiance (3, P), usable (3, P) bool).

    Specular only adds light, so an observation never lies below the composited diffuse radiance C. Pixels where the
    current C is more than ``tau`` BELOW the observation are treated as specular and dropped; all other pixels are
    fitted by ridge-regularised least squares (the usable pixels alone leave neighbouring patches nearly collinear, and
    an unbounded solve produces cancelling albedos). The first round fits every usable pixel, so that underestimated
    albedos are raised before any trimming decides what is specular; the result is the darkest clean observation.
    """
    albedo = None
    eye = torch.eye(obs[0][0].shape[0], device=obs[0][0].device)
    for c in range(3):
        a = torch.full((eye.shape[0],), 0.2, device=eye.device)
        mats = [(w.T * basis[:, c][None], rad[c], usable[c]) for w, basis, rad, usable in obs]      # (P, N) per observation
        for round_ in range(rounds):
            mat, rhs = torch.zeros_like(eye), torch.zeros_like(a)      # normal equations, accumulated per observation
            for m, r, usable in mats:
                use = (usable if round_ == 0 else usable & (r - m @ a < tau)).float()
                mw = m * use[:, None]
                mat += mw.T @ m
                rhs += mw.T @ r
            lam = ridge * mat.diagonal().mean()
            a = torch.linalg.solve(mat + lam * eye, rhs + lam * a).clamp(0.0, 0.95)
        albedo = a[:, None] if albedo is None else torch.cat([albedo, a[:, None]], 1)
    return albedo, {}


@torch.no_grad()
def analyse_scene(scene_dir: Path, renderer, device, tau: float, ridge: float, n_views: int = 0) -> dict:
    scene, frames, meta = load_scene(scene_dir, device)
    n = scene.n_gaussians
    fit_views = [v for v in range(len(frames)) if v not in HOLDOUT]
    if n_views:  # fewer views, spread evenly over the fitting arc
        fit_views = [fit_views[i] for i in sorted(set(int(round(x)) for x in np.linspace(0, len(fit_views) - 1, n_views)))]
    gt_albedo = scene.materials().albedo

    obs = []
    for v in fit_views:
        f = frames[v]
        w, alpha = splat(renderer, scene, f["camera"], {"w": torch.eye(n, device=device)})
        rad = f["stored"] if "stored" in f else png(scene_dir / f"images/{v:03d}.png").to(device)
        usable = (rad < CLIP) & (alpha[0] >= SOLID)[None]
        obs.append((w["w"].flatten(1), diffuse_basis(scene, f["light"]), rad.flatten(1), usable.flatten(1)))
    albedo, info = solve_albedo(obs, tau, ridge)

    # identifiability: unclipped observations per patch (weighted by its compositing weight)
    seen = sum(((o[0] * o[3].float().mean(0, keepdim=True)) .sum(1)) for o in obs)
    oracle = gt_albedo
    info.update({
        "patches_without_unclipped_observation": int((seen < 0.5).sum()),
        "albedo_rmse": float((albedo - oracle).square().mean().sqrt()),
        "albedo_psnr": float(-10 * torch.log10((albedo - oracle).square().mean() / oracle.square().mean())),
    })

    # diffuse pass of the held-out views: oracle albedo (ceiling), the solved albedo, and a flat guess
    results = {"scene": scene_dir.name, "shape": meta.get("shape"), **info}
    est = GaussianBRDFField(scene.means.clone(), initial_scale=0.055).to(device)
    est.initialize_from_npz(str(scene_dir / "gaussian_brdf_gt.npz"), mode="geometry")
    flat = GaussianBRDFField(scene.means.clone(), initial_scale=0.055).to(device)
    flat.initialize_from_npz(str(scene_dir / "gaussian_brdf_gt.npz"), mode="geometry")
    with torch.no_grad():
        est.base_color_logits.copy_(inverse_sigmoid((albedo / est.materials().diffuse_weight).clamp(1e-4, 1 - 1e-4)))
        flat.base_color_logits.copy_(inverse_sigmoid(torch.full_like(albedo, 0.25 / 0.75)))
    for name, model in (("oracle_albedo", scene), ("solved_albedo", est), ("flat_0.25", flat)):
        for split, views in (("holdout", HOLDOUT), ("fit", fit_views[:3])):
            rows = []
            for v in views:
                out = renderer(model, frames[v]["camera"], light=frames[v]["light"]).diffuse
                target = png(scene_dir / f"diffuse/{v:03d}.png").to(device)
                rows.append((float(psnr_torch(out[None], target[None])), float(ssim_torch(out[None], target[None]))))
            results[f"{name}_{split}"] = {"psnr": float(np.mean([r[0] for r in rows])), "ssim": float(np.mean([r[1] for r in rows]))}
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=int, nargs="+", default=[70])
    parser.add_argument("--tau", type=float, default=0.02, help="an observation more than this above the current diffuse is specular")
    parser.add_argument("--ridge", type=float, default=1e-3, help="proximal regulariser relative to the data term")
    parser.add_argument("--views", type=int, default=0, help="number of fitting views (0 = all nine)")
    parser.add_argument("--out", default=str(HERE / "results" / "patch_albedo.json"))
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    torch.cuda.set_per_process_memory_fraction(0.12, 0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from mvbrdf_shr.world.renderer import GaussianBRDFRenderer
    renderer = GaussianBRDFRenderer(backend="auto")
    rows = []
    for s in args.scenes:
        r = analyse_scene(BENCH / "scenes" / "test" / f"scene_{s:04d}", renderer, device, args.tau, args.ridge, args.views)
        rows.append(r)
        print(f"{r['scene']} ({r['shape']}): albedo RMSE {r['albedo_rmse']:.4f} | diffuse PSNR holdout: oracle {r['oracle_albedo_holdout']['psnr']:.2f}, "
              f"solved {r['solved_albedo_holdout']['psnr']:.2f} (SSIM {r['solved_albedo_holdout']['ssim']:.4f}), "
              f"flat {r['flat_0.25_holdout']['psnr']:.2f}; fit views: solved {r['solved_albedo_fit']['psnr']:.2f}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"tau": args.tau, "ridge": args.ridge, "views": args.views, "scenes": rows}, indent=1), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
