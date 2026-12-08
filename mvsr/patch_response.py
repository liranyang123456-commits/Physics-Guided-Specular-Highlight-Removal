#!/usr/bin/env python3
"""Per-patch light inventory and light response on world_benchmark_v2. Read-only.

A patch is one surface Gaussian (the benchmark's "面片"). For every patch and every view the generator's light is
known, so the patch response is computed analytically with the project's own shading routine (``_shade_sh``):
diffuse and specular radiance, the light intensity at which the patch saturates, the intensity below which its
specular share is negligible, and whether the patch is seen without highlight in another view.

Visibility of a patch in a view is its total compositing weight in that image (one-hot channel rendering), relative
to its own best view. No depth maps are used: the objects are not opaque (384 Gaussians of scale 0.055 leave gaps),
so a pixel is a blend of front and back patches and the rendered depth is not a surface depth.

Run inside WSL (physgen_shr env):
    python -I -u patch_response.py --splits train val test
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJ = Path("/mnt/g/SpecularReflectionRemoving/mvbrdf_shr")
BENCH = PROJ / "data" / "world_benchmark_v2"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJ))

from mvbrdf_shr.world.camera import PerspectiveCamera  # noqa: E402
from mvbrdf_shr.world.lighting import WorldLight  # noqa: E402
from mvbrdf_shr.world.renderer import GaussianBRDFRenderer  # noqa: E402
from mvbrdf_shr.world.scene import GaussianBRDFField  # noqa: E402

HL_ABS = 0.08     # a patch is highlighted in a view when its mean specular radiance reaches the renderer's mask threshold
SHARE = 0.20      # ... and its texture counts as intact when specular / (diffuse + specular) is below this
VIS_REL = 0.25    # visible when the patch carries a quarter of the compositing weight it has in its best view
VIS_MIN = 0.05    # ... and that best weight is at least 5 % of a pixel
SHARE_WEAK = 0.10  # light intensity below which the specular share of a patch is below 10 %


def png(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def load_scene(scene_dir: Path, device):
    meta = json.loads((scene_dir / "transforms.json").read_text(encoding="utf-8"))
    with np.load(scene_dir / "gaussian_brdf_gt.npz") as arrays:
        scene = GaussianBRDFField(torch.from_numpy(arrays["position"]).float(), initial_scale=0.055).to(device)
    scene.initialize_from_npz(str(scene_dir / "gaussian_brdf_gt.npz"), mode="oracle")
    scene.eval()
    size = meta["w"]
    frames = []
    for index, item in enumerate(meta["frames"]):
        K = torch.tensor([[meta["fl_x"], 0.0, meta["cx"]], [0.0, meta["fl_y"], meta["cy"]], [0.0, 0.0, 1.0]])
        c2w = torch.tensor(item["transform_matrix"]).float() @ torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0]))
        light = WorldLight(
            env_sh=torch.tensor(item["env_sh"], device=device).float().reshape(9, 3),
            direction=torch.tensor(item["light_direction"], device=device).float(),
            intensity=torch.tensor([float(item["light_intensity"])], device=device),
            color=torch.tensor(item["light_color"], device=device).float(),
            position=torch.zeros(3, device=device),
            point_weight=torch.tensor([float(item["point_light_weight"])], device=device))
        frames.append({"camera": PerspectiveCamera(K, c2w, size, size, index).to(device), "light": light,
                       "stored": png(scene_dir / f"images/{index:03d}.png").to(device)})
    return scene, frames, meta


def splat(renderer: GaussianBRDFRenderer, scene, camera, attributes):
    """Composite arbitrary per-Gaussian attributes with the renderer's active backend (private method, read-only use)."""
    raster = renderer._splat_gsplat if renderer.active_backend(scene.means.device) == "gsplat" else renderer._splat_torch
    return raster(scene, camera, attributes)


def quant(values: torch.Tensor, qs=(0.1, 0.5, 0.9)) -> list:
    values = values[torch.isfinite(values)]
    if values.numel() < 2:
        return []
    return [round(float(q), 4) for q in torch.quantile(values, torch.tensor(qs, device=values.device))]


@torch.no_grad()
def analyse_scene(scene_dir: Path, renderer: GaussianBRDFRenderer, device, want_panel: bool):
    scene, frames, meta = load_scene(scene_dir, device)
    materials = scene.materials()
    n_patches, n_views = scene.n_gaussians, len(frames)
    eye = torch.eye(n_patches, device=device)
    intensity = torch.tensor([float(f["light"].intensity) for f in frames], device=device).view(n_views, 1, 1)
    diff, diff_amb, spec, weight, image = [], [], [], [], []
    for f in frames:
        ambient_only, _ = renderer._shade_sh(scene, materials, f["camera"], dataclasses.replace(f["light"], intensity=torch.zeros_like(f["light"].intensity)))
        full, specular = renderer._shade_sh(scene, materials, f["camera"], f["light"])
        diff_amb.append(ambient_only)
        diff.append(full)
        spec.append(specular)
        w, alpha = splat(renderer, scene, f["camera"], {"w": eye})
        weight.append(w["w"].flatten(1).sum(1))                     # (N,) total compositing weight of each patch
        far = (scene.means - f["camera"].center).norm(dim=-1) > f["camera"].center.norm()   # patch behind the object centre
        solid = alpha[0] > 0.9
        stored = renderer(scene, f["camera"], light=f["light"])
        gt_diffuse = png(scene_dir / f"diffuse/{len(image):03d}.png").to(device)
        image.append({"rerender_psnr": float(-10 * (stored.full - f["stored"]).square().mean().clamp(min=1e-12).log10()),
                      "see_through": float(w["w"][far].sum(0)[solid].sum() / alpha[0][solid].sum().clamp(min=1e-6)),
                      # share of object pixels at display white in the stored 8-bit images
                      "clipped_input": float(((f["stored"] >= 254 / 255) & solid[None]).sum() / (3 * solid.sum())),
                      "clipped_gt": float(((gt_diffuse >= 254 / 255) & solid[None]).sum() / (3 * solid.sum()))})
    diff, diff_amb, spec, weight = (torch.stack(t) for t in (diff, diff_amb, spec, weight))   # (V, N, 3), (V, N, 3), (V, N, 3), (V, N)

    best = weight.max(0, keepdim=True).values
    visible = (weight / best.clamp(min=1e-9) >= VIS_REL) & (best >= VIS_MIN)                      # (V, N)
    spec_share = spec.mean(-1) / (diff.mean(-1) + spec.mean(-1)).clamp(min=1e-9)                 # (V, N)
    highlighted = visible & (spec.mean(-1) >= HL_ABS)
    intact = visible & (spec_share < SHARE)
    # radiance(E) = diff_amb + E * slope, so E_sat is where the brightest channel reaches display white
    slope = (diff - diff_amb + spec) / intensity
    e_sat = (1.0 - diff_amb.max(-1).values).clamp(min=0) / slope.max(-1).values.clamp(min=1e-9)
    # specular share(E) < SHARE_WEAK  <=>  E < E_weak (no finite E_weak when the diffuse share is too small)
    a, d, s = diff_amb.mean(-1), (diff - diff_amb).mean(-1) / intensity[..., 0], spec.mean(-1) / intensity[..., 0]
    e_weak = torch.where(0.9 * s > SHARE_WEAK * d, SHARE_WEAK * a / (0.9 * s - SHARE_WEAK * d).clamp(min=1e-9),
                         torch.full_like(s, float("inf")))
    seen_anywhere = visible.any(0)
    clean_any = (visible & ~highlighted).any(0)
    intact_any = intact.any(0)

    rows = []
    for v, f in enumerate(frames):
        light_dir = torch.nn.functional.normalize(f["light"].direction, dim=-1)
        rows.append({
            "scene": scene_dir.name, "view": v, "shape": meta.get("shape"), "intensity": float(intensity[v]),
            "color": [float(c) for c in f["light"].color], "ambient": float(f["light"].env_sh[0].mean()),
            "light_vs_camera_deg": float(torch.rad2deg(torch.arccos((light_dir * torch.nn.functional.normalize(f["camera"].center, dim=0)).sum().clamp(-1, 1)))),
            **image[v],
            "visible_patches": int(visible[v].sum()), "highlighted_of_visible": float(highlighted[v].sum() / visible[v].sum().clamp(min=1)),
            "intact_of_visible": float(intact[v].sum() / visible[v].sum().clamp(min=1)),
            "mean_specular_share": float(spec_share[v][visible[v]].mean()),
            "highlighted_recoverable_other_view": float(clean_any[highlighted[v]].float().mean()) if int(highlighted[v].sum()) else float("nan"),
        })
    hl_pairs = highlighted & clean_any[None]
    scene_stats = {
        "scene": scene_dir.name, "shape": meta.get("shape"), "patches": n_patches,
        "patches_seen_in_some_view": float(seen_anywhere.float().mean()),
        "views_per_patch": quant(visible.float().sum(0)),
        "highlighted_pairs": int(highlighted.sum()), "highlighted_pairs_with_clean_view": int(hl_pairs.sum()),
        "highlighted_pairs_with_intact_view": int((highlighted & intact_any[None]).sum()),
        "clean_views_per_highlighted_pair": quant((visible & ~highlighted).float().sum(0).expand(n_views, -1)[highlighted]),
        "e_sat_of_visible": quant(e_sat[visible]), "e_sat_of_highlighted": quant(e_sat[highlighted]),
        "e_weak_of_highlighted": quant(e_weak[highlighted]),
        "share_at_nominal_of_visible": quant(spec_share[visible]),
        "asymptotic_share_of_highlighted": quant((s / (d + s))[highlighted]),
        "fraction_highlighted_never_weak": float((~torch.isfinite(e_weak[highlighted])).float().mean()) if int(highlighted.sum()) else float("nan"),
    }
    panel = None
    if want_panel:
        tiles = []
        for v, f in enumerate(frames):
            hl_map, _ = splat(renderer, scene, f["camera"], {"x": highlighted[v].float()[:, None]})
            lost_map, _ = splat(renderer, scene, f["camera"], {"x": (highlighted[v] & ~clean_any).float()[:, None]})
            tiles.append((f["stored"], renderer(scene, f["camera"], light=f["light"]).diffuse,
                          hl_map["x"].repeat(3, 1, 1), lost_map["x"].repeat(3, 1, 1)))
        panel = torch.cat([torch.cat([t[k] for t in tiles], dim=2) for k in range(4)], dim=1)   # input | GT | highlighted | no clean view
    return rows, scene_stats, panel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--panel", default="scene_0075", help="scene folder name for the illustration (\"\" for none)")
    parser.add_argument("--out", default=str(HERE / "results" / "patch_response.json"))
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.12, 0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    renderer = GaussianBRDFRenderer(backend="auto")
    print(f"backend {renderer.active_backend(device)}", flush=True)

    all_rows, all_scenes, report = [], [], {"device": str(device), "splits": {}}
    for split in args.splits:
        for scene_dir in sorted((BENCH / "scenes" / split).glob("scene_*")):
            rows, stats, panel = analyse_scene(scene_dir, renderer, device, scene_dir.name == args.panel)
            for r in rows:
                r["split"] = split
            stats["split"] = split
            all_rows += rows
            all_scenes.append(stats)
            print(f"{split} {scene_dir.name} ({stats['shape']}): patches {stats['patches']}, seen {stats['patches_seen_in_some_view']:.3f}, "
                  f"views/patch {stats['views_per_patch']}, highlighted pairs {stats['highlighted_pairs']} of which with a clean view "
                  f"{stats['highlighted_pairs_with_clean_view']}; E_sat(visible) {stats['e_sat_of_visible']}; see-through "
                  f"{np.mean([r['see_through'] for r in rows]):.3f}", flush=True)
            if panel is not None:
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray((panel.permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)).save(
                    Path(args.out).with_name(f"patch_panel_{scene_dir.name}.png"))

        rows = [r for r in all_rows if r["split"] == split]
        scenes = [s for s in all_scenes if s["split"] == split]
        views = sorted({r["view"] for r in rows})
        mean = lambda vals: float(np.mean(vals)) if len(vals) else float("nan")  # noqa: E731
        total_hl = sum(s["highlighted_pairs"] for s in scenes)
        report["splits"][split] = {
            "scenes": len(scenes), "frames": len(rows),
            "rerender_psnr_min": min(r["rerender_psnr"] for r in rows),
            "see_through_mean": mean([r["see_through"] for r in rows]),
            "intensity_by_view": {v: round(next(r["intensity"] for r in rows if r["view"] == v), 2) for v in views},
            "light_vs_camera_deg_max": max(r["light_vs_camera_deg"] for r in rows),
            "colors": sorted({tuple(r["color"]) for r in rows}),
            "ambient_values": sorted({round(r["ambient"], 3) for r in rows}),
            "highlighted_fraction_by_view": {v: round(mean([r["highlighted_of_visible"] for r in rows if r["view"] == v]), 4) for v in views},
            "patches_never_seen_fraction": 1.0 - mean([s["patches_seen_in_some_view"] for s in scenes]),
            "views_per_patch_median": mean([s["views_per_patch"][1] for s in scenes]) if scenes[0]["views_per_patch"] else None,
            "highlighted_pairs": total_hl,
            "highlighted_pairs_with_clean_view": sum(s["highlighted_pairs_with_clean_view"] for s in scenes) / max(total_hl, 1),
            "highlighted_pairs_with_intact_view": sum(s["highlighted_pairs_with_intact_view"] for s in scenes) / max(total_hl, 1),
            "mean_specular_share": mean([r["mean_specular_share"] for r in rows]),
            "clipped_pixel_fraction": {"input": mean([r["clipped_input"] for r in rows]), "gt_diffuse": mean([r["clipped_gt"] for r in rows])},
        }
        print(json.dumps(report["splits"][split], indent=1), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": report, "scenes": all_scenes, "frames": all_rows}, indent=1), encoding="utf-8")
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
