#!/usr/bin/env python3
"""Stage 2 of the per-patch solve: with the albedo fixed from the lower-envelope solve, fit every patch's specular
BRDF (specular energy, roughness, metalness) on the fitting views, then test the fitted response where it was never
observed: on the held-out views and under other light intensities. Read-only on the benchmark.

Protocol as patch_albedo.py (fit on 9 views, hold out 0/4/8). Run inside WSL (physgen_shr env):
    python -I -u patch_brdf.py --scenes 70 71 72 [--steps 400]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import patch_albedo as pa  # noqa: E402
from patch_response import load_scene, png, splat  # noqa: E402

from mvbrdf_shr.metrics import psnr_torch  # noqa: E402
from mvbrdf_shr.world.renderer import GaussianBRDFRenderer  # noqa: E402
from mvbrdf_shr.world.scene import GaussianBRDFField, GaussianMaterials, inverse_sigmoid  # noqa: E402


def geometry_scene(scene_dir: Path, scene, device) -> GaussianBRDFField:
    """Geometry of the benchmark (positions, scales, rotations, normals, opacity) with generic materials."""
    geo = GaussianBRDFField(scene.means.clone(), initial_scale=0.055).to(device)
    geo.initialize_from_npz(str(scene_dir / "gaussian_brdf_gt.npz"), mode="geometry")
    for p in geo.parameters():
        p.requires_grad_(False)
    return geo


def tilted(light, a: float, b: float):
    """The light direction moved by angles a and b (radians) in its tangent plane; everything else unchanged."""
    d = torch.nn.functional.normalize(light.direction, dim=-1)
    t1 = torch.nn.functional.normalize(torch.linalg.cross(d, torch.tensor([0.0, 0.0, 1.0], device=d.device)
                                                          if abs(d[2]) < 0.9 else torch.tensor([1.0, 0.0, 0.0], device=d.device)), dim=-1)
    t2 = torch.linalg.cross(d, t1)
    return dataclasses.replace(light, direction=torch.nn.functional.normalize(d + torch.tan(torch.tensor(a, device=d.device)) * t1
                                                                              + torch.tan(torch.tensor(b, device=d.device)) * t2, dim=-1))


@torch.no_grad()
def observations(scene_dir: Path, scene, frames, geo, renderer, device, views, sweep: int = 0, bracket=()):
    """One observation per (camera, light). sweep = 0: the benchmark's own light per view (stored image).
    sweep = k > 0: a k x k grid of light directions tilted by up to 40 degrees around it, rendered by the simulator.
    bracket: the same lights also observed at these intensity scales, where the highlights stop saturating."""
    out = []
    for v in views:
        f = frames[v]
        w, alpha = splat(renderer, scene, f["camera"], {"w": torch.eye(scene.n_gaussians, device=device)})
        if sweep == 0:
            rad = f["stored"] if "stored" in f else png(scene_dir / f"images/{v:03d}.png").to(device)
            lights = [(f["light"], rad)]
        else:
            lights = []
            for a in np.linspace(-40, 40, sweep) * np.pi / 180:
                for b in np.linspace(-40, 40, sweep) * np.pi / 180:
                    light = tilted(f["light"], float(a), float(b))
                    lights.append((light, renderer(scene, f["camera"], light=light).full))
        base = list(lights)
        for scale in bracket:
            dim = [dataclasses.replace(light, intensity=light.intensity * scale) for light, _ in base]
            lights += [(light, renderer(scene, f["camera"], light=light).full) for light in dim]
        for light, rad in lights:
            usable = (rad < pa.CLIP) & (alpha[0] >= pa.SOLID)[None]
            out.append({"camera": f["camera"], "light": light, "rad": rad, "usable": usable, "alpha": alpha,
                        "w": w["w"].flatten(1), "basis": pa.diffuse_basis(scene, light)})
    return out


def materials_of(albedo: torch.Tensor, spec_logit, rough_logit, metal_logit) -> GaussianMaterials:
    d = albedo.amax(1, keepdim=True).clamp(0.05, 0.98)                 # diffuse energy share; keeps base colour <= 1
    s = torch.sigmoid(spec_logit) * (1.0 - d - 0.01)
    return GaussianMaterials(albedo=albedo, diffuse_weight=d, specular=s, absorption=(1.0 - d - s).clamp(min=1e-4),
                             roughness=0.04 + 0.96 * torch.sigmoid(rough_logit), metalness=torch.sigmoid(metal_logit))


def render(geo, renderer, camera, light, materials) -> torch.Tensor:
    diffuse_g, specular_g = renderer._shade_sh(geo, materials, camera, light)
    return splat(renderer, geo, camera, {"c": diffuse_g + specular_g})[0]["c"], diffuse_g, specular_g


def fit_specular(geo, renderer, obs, albedo: torch.Tensor, steps: int, device, mode: str):
    """mode "photometric": L1 between the rendered full radiance and the observation.
    mode "excess": explain only the light that the solved diffuse leaves unexplained (R - D on unclipped pixels), with
    an L1 sparsity prior on the specular energy so that patches never seen with a highlight stay matte."""
    n = albedo.shape[0]
    s0 = 0.2 if mode == "photometric" else 0.05
    spec = inverse_sigmoid(torch.full((n, 1), s0, device=device)).requires_grad_(True)
    rough = torch.full((n, 1), -0.85, device=device).requires_grad_(True)        # roughness 0.25
    metal = torch.full((n, 1), -3.0, device=device).requires_grad_(True)         # metalness 0.05
    opt = torch.optim.Adam([spec, rough, metal], lr=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    with torch.enable_grad():
        for step in range(steps):
            loss = 0.0
            for o in obs:
                image, diffuse_g, specular_g = render(geo, renderer, o["camera"], o["light"], materials_of(albedo, spec, rough, metal))
                if mode == "photometric":
                    image = image.clamp(0, 1)
                    term = ((image - o["rad"]).abs() * o["usable"]).sum() + 0.1 * (torch.relu(1.0 - image) * ~o["usable"]).sum()
                else:
                    with torch.no_grad():
                        diffuse = splat(renderer, geo, o["camera"], {"c": diffuse_g})[0]["c"]
                    specular = splat(renderer, geo, o["camera"], {"c": specular_g})[0]["c"]
                    term = ((specular - (o["rad"] - diffuse).clamp(min=0)).abs() * o["usable"]).sum()
                    term = term + 0.1 * (torch.relu((1.0 - diffuse.clamp(0, 1)) - specular) * ~o["usable"]).sum()
                loss = loss + term / o["usable"].sum().clamp(min=1)
            loss = loss + 0.02 * torch.sigmoid(spec).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                spec.clamp_(-6, 6)
                rough.clamp_(-8, 4)
                metal.clamp_(-8, 6)
    return spec.detach(), rough.detach(), metal.detach()


def peak_specular(m: GaussianMaterials) -> torch.Tensor:
    """Specular radiance of each patch for light and view along its normal (n = l = v = h), unit light colour,
    intensity 16: a configuration-independent measure of the patch's specular strength."""
    a2 = m.roughness.square().square()
    f0 = 0.04 * (1 - m.metalness) + m.albedo * m.metalness
    return (m.specular * (1.0 / (math.pi * a2)) * f0 / 4.0 * 16.0).mean(1)


@torch.no_grad()
def analyse_scene(scene_dir: Path, renderer, device, tau: float, ridge: float, steps: int, mode: str, sweep: int, bracket) -> dict:
    scene, frames, meta = load_scene(scene_dir, device)
    fit_views = [v for v in range(len(frames)) if v not in pa.HOLDOUT]
    obs = observations(scene_dir, scene, frames, scene, renderer, device, fit_views, sweep, bracket)
    albedo, _ = pa.solve_albedo([(o["w"], o["basis"], o["rad"].flatten(1), o["usable"].flatten(1)) for o in obs], tau, ridge)
    geo = geometry_scene(scene_dir, scene, device)
    spec, rough, metal = fit_specular(geo, renderer, obs, albedo, steps, device, mode)
    fitted = materials_of(albedo, spec, rough, metal)
    truth = scene.materials()

    row = {"scene": scene_dir.name, "shape": meta.get("shape"), "observations": len(obs), "albedo_rmse": float((albedo - truth.albedo).square().mean().sqrt()),
           "roughness_mae": float((fitted.roughness - truth.roughness).abs().mean()),
           "peak_specular_log10_mae": float((torch.log10(peak_specular(fitted) + 1e-6) - torch.log10(peak_specular(truth) + 1e-6)).abs().mean())}
    # held-out views: reconstruct the full radiance (specular included) and the diffuse pass
    full, diffuse, delta = [], [], []
    for v in pa.HOLDOUT:
        f = frames[v]
        image, _, _ = render(geo, renderer, f["camera"], f["light"], fitted)
        stored_in = f["stored"] if "stored" in f else png(scene_dir / f"images/{v:03d}.png").to(device)
        full.append(float(psnr_torch(image.clamp(0, 1)[None], stored_in[None])))
        gt_diffuse, _ = renderer._shade_sh(scene, truth, f["camera"], f["light"])
        pred_diffuse, _ = renderer._shade_sh(geo, fitted, f["camera"], f["light"])
        diffuse.append(float(psnr_torch(splat(renderer, geo, f["camera"], {"c": pred_diffuse})[0]["c"].clamp(0, 1)[None],
                                        splat(renderer, scene, f["camera"], {"c": gt_diffuse})[0]["c"].clamp(0, 1)[None])))
        # response to another light intensity, never seen during the fit
        for scale in (0.5, 2.0):
            light = dataclasses.replace(f["light"], intensity=f["light"].intensity * scale)
            a, _, _ = render(geo, renderer, f["camera"], light, fitted)
            b, _, _ = render(scene, renderer, f["camera"], light, truth)
            delta.append(float(psnr_torch(a.clamp(0, 1)[None], b.clamp(0, 1)[None])))
    row.update({"holdout_full_psnr": float(np.mean(full)), "holdout_diffuse_psnr": float(np.mean(diffuse)),
                "holdout_intensity_x0.5_x2_psnr": delta})
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=int, nargs="+", default=[70])
    parser.add_argument("--tau", type=float, default=0.02)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--mode", choices=["photometric", "excess"], default="excess")
    parser.add_argument("--sweep", type=int, default=0, help="k x k tilted light directions per fitting camera (0 = benchmark lights)")
    parser.add_argument("--bracket", type=float, nargs="*", default=[], help="also observe every light at these intensity scales")
    parser.add_argument("--out", default=str(HERE / "results" / "patch_brdf.json"))
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    torch.cuda.set_per_process_memory_fraction(0.12, 0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    renderer = GaussianBRDFRenderer(backend="auto")
    rows = []
    for s in args.scenes:
        r = analyse_scene(pa.BENCH / "scenes" / "test" / f"scene_{s:04d}", renderer, device, args.tau, args.ridge, args.steps, args.mode, args.sweep, args.bracket)
        rows.append(r)
        print(f"{r['scene']} ({r['shape']}): albedo RMSE {r['albedo_rmse']:.4f}; roughness MAE {r['roughness_mae']:.3f}; peak specular |log10 ratio| {r['peak_specular_log10_mae']:.3f}; "
              f"({r['observations']} obs) | holdout full-radiance PSNR {r['holdout_full_psnr']:.2f}, diffuse {r['holdout_diffuse_psnr']:.2f}; "
              f"other intensities x0.5 / x2 PSNR vs truth: {[round(x, 2) for x in r['holdout_intensity_x0.5_x2_psnr']]}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"steps": args.steps, "mode": args.mode, "sweep": args.sweep, "bracket": args.bracket, "scenes": rows}, indent=1), encoding="utf-8")
    print("wrote", args.out, "mean holdout full PSNR", float(np.mean([r["holdout_full_psnr"] for r in rows])))


if __name__ == "__main__":
    main()
