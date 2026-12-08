"""Stage 2 of the hi-res suite: render the multi-view images of every scene with the method's own GaussianBRDFRenderer (CONTROLLED variant).

Run in the 'vggt' environment (gsplat).  The ground-truth Gaussian BRDF field of data/world_benchmark_hires/gaussians/<name>.npz is
rendered at ``--size`` px from 24 orbit cameras (elevation -17..+40 deg) with the lighting model of generate_world_benchmark.py.
Input = diffuse + specular (clamped), diffuse GT = diffuse lobe only; both truncated to 8 bit exactly like the v2 benchmark.

PROVENANCE: the diffuse ground truth of these scenes is produced by the *same* renderer that the method fits (analytic GGX
Cook-Torrance, per-Gaussian shading, gsplat splatting) -> controlled benchmark, not an independent measurement.  The independent
variant is scripts/hires_render_mitsuba.py.

Writes data/world_benchmark_hires/scenes/<name>_<size>/{images,diffuse,specular,alpha}/NNN.png, transforms.json (fl_x, cx, ..., per-frame
camera + lighting, as the v2 benchmark), gaussian_brdf_gt.npz (geometry prior; the material keys are those of the GT field and are NOT
read by the optimisation: gaussian_init: geometry imports only position/scale/quaternion/normal/opacity), points.npy, point_colors.npy,
stats.json (saturation, coverage, input PSNR).

    python scripts/hires_render_gt.py --shapes gear bunny --size 256
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys

import hires_common as hc  # noqa: F401  (py3.9 shim; must come first)
import numpy as np
import torch
from PIL import Image

import hires_shapes as hs
from generate_world_benchmark import save_gray, save_rgb
from mvbrdf_shr.world.renderer import GaussianBRDFRenderer

PRIOR_KEYS = ("position", "scale", "quaternion", "opacity", "normal", "albedo", "specular", "roughness", "metalness", "absorption")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shapes", nargs="*", default=list(hs.SUITE))
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--views", type=int, default=hc.N_VIEWS)
    parser.add_argument("--intensity-scale", type=float, default=1.0, help="multiplier of the directional light (1 = v2 benchmark)")
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    device = torch.device("cuda")
    renderer = GaussianBRDFRenderer(backend="gsplat").to(device)
    K = hc.intrinsics(args.size, device)
    convert = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0], device=device))
    for name in args.shapes:
        n_g, _, style, seed = hs.SUITE[name]
        src = hc.DATA / "gaussians" / f"{name}.npz"
        scene_dir = hc.DATA / "scenes" / f"{name}_{args.size}{args.suffix}"
        for kind in ("images", "diffuse", "specular", "alpha"):
            (scene_dir / kind).mkdir(parents=True, exist_ok=True)
        field = hc.load_gt_field(src, device)
        arr = np.load(src)
        np.savez(scene_dir / "gaussian_brdf_gt.npz", **{k: arr[k] for k in PRIOR_KEYS})
        np.save(scene_dir / "points.npy", arr["position"])
        np.save(scene_dir / "point_colors.npy", arr["albedo"])
        tr = {"fl_x": args.size * 0.9, "fl_y": args.size * 0.9, "cx": args.size / 2, "cy": args.size / 2, "w": args.size, "h": args.size,
              "shape": name, "renderer": "GaussianBRDFRenderer (method's own; controlled variant)", "frames": []}
        stats = {"views": []}
        for view in range(args.views):
            camera, light, c2w = hc.view_camera_and_light(seed, view, args.views, args.size, K, device, args.intensity_scale)
            with torch.no_grad():
                out = renderer(field, camera, light=light)
            save_rgb(out.full, scene_dir / "images" / f"{view:03d}.png")
            save_rgb(out.diffuse, scene_dir / "diffuse" / f"{view:03d}.png")
            save_rgb(out.specular, scene_dir / "specular" / f"{view:03d}.png")
            save_gray(out.alpha, scene_dir / "alpha" / f"{view:03d}.png")
            obj = out.alpha[0] > 0.5
            stats["views"].append({
                "coverage": float(obj.float().mean()),
                "input_psnr_vs_diffuse": hc.psnr_t(out.full, out.diffuse),
                "sat_diffuse": float((out.diffuse.amax(0)[obj] >= 0.99).float().mean()) if obj.any() else 0.0,
                "sat_input": float((out.full.amax(0)[obj] >= 0.99).float().mean()) if obj.any() else 0.0,
                "mean_diffuse": float(out.diffuse[:, obj].mean()) if obj.any() else 0.0,
                "spec_share": float((out.specular.mean(0)[obj] > 0.02).float().mean()) if obj.any() else 0.0,
            })
            tr["frames"].append({
                "file_path": f"images/{view:03d}.png", "diffuse_path": f"diffuse/{view:03d}.png",
                "transform_matrix": (c2w @ convert).detach().cpu().tolist(),
                "light_position": light.position.detach().cpu().tolist(), "light_direction": light.direction.detach().cpu().tolist(),
                "light_color": light.color.detach().cpu().tolist(), "point_light_weight": float(light.point_weight),
                "light_intensity": float(light.intensity), "env_sh": light.env_sh.detach().cpu().tolist()})
        (scene_dir / "transforms.json").write_text(json.dumps(tr, indent=2), encoding="utf-8")
        agg = {k: float(np.mean([v[k] for v in stats["views"]])) for k in stats["views"][0]}
        stats["mean"] = agg
        stats.update({"n_gaussians": int(n_g), "size": args.size, "views_total": args.views, "intensity_scale": args.intensity_scale})
        (scene_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(name, args.size, json.dumps({k: round(v, 3) for k, v in agg.items()}), flush=True)
        del field
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
