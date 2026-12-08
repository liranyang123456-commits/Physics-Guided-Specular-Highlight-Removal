"""Per-vertex procedural materials: mucosa-like albedo with vessel networks, and dry / normal / wet / fluid roughness regions."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from . import noise

# linear-RGB tissue tones to mix.  Calibrated (G8) against real C3VD frames of the colon phantoms, whose linear RGB
# over grey is about (1.73, 0.78, 0.49): red-brown / tan mucosa with orange-brown stain patches.
PALETTE = (
    (0.66, 0.285, 0.178),
    (0.78, 0.36, 0.23),
    (0.58, 0.24, 0.15),
    (0.72, 0.31, 0.17),
    (0.84, 0.42, 0.29),
    (0.62, 0.25, 0.16),
    (0.70, 0.33, 0.12),  # orange-brown stain
    (0.50, 0.22, 0.17),  # mauve-brown
)
VESSEL_RGB = (0.36, 0.05, 0.06)
REGIONS = ("dry", "normal", "wet", "fluid")  # region codes 0..3 in scene.json / mesh.npz


@dataclass
class MaterialConfig:
    seed: int = 0
    wet_fraction: float = 0.30
    fluid_fraction: float = 0.05
    ior_tissue: float = 1.40
    ior_fluid: float = 1.34
    vessel_strength: float = 0.45
    palette_size: int = 4
    base_scale: float = 2.5  # low-frequency colour variation (cycles per model radius)
    mottle_scale: float = 24.0  # fine mottling
    vessel_scales: tuple = ((3.0, 0.030), (7.0, 0.012))  # (cells per radius, half width in radii)
    roughness: dict = field(
        default_factory=lambda: dict(dry=(0.30, 0.50), normal=(0.12, 0.30), wet=(0.06, 0.12), fluid=(0.05, 0.08))
    )


def _lowest(x, frac):
    if frac <= 0:
        return torch.zeros_like(x, dtype=torch.bool)
    return x <= torch.quantile(x, frac)


def make(verts, cfg: MaterialConfig) -> dict:
    """verts (V, 3) on the GPU -> per-vertex material arrays (numpy)."""
    dev, s = verts.device, cfg.seed
    g = torch.Generator(device=dev).manual_seed(s)
    rnd = torch.rand(verts.shape[0], generator=g, device=dev)

    # roughness regions from a low-frequency field: fluid = lowest part, wet = next band, the rest split in dry / normal
    field = noise.fbm(verts * 3.0, s + 11, octaves=4)
    fluid = _lowest(field, cfg.fluid_fraction)
    wet = _lowest(field, cfg.fluid_fraction + cfg.wet_fraction) & ~fluid
    rest = ~(fluid | wet)
    split = noise.fbm(verts * 5.0, s + 12, octaves=3)
    thr = torch.quantile(split[rest], 0.5) if bool(rest.any()) else 0.0
    dry, normal = rest & (split >= thr), rest & (split < thr)
    region = torch.zeros(verts.shape[0], dtype=torch.uint8, device=dev)
    region[normal], region[wet], region[fluid] = 1, 2, 3
    rough = torch.zeros(verts.shape[0], device=dev)
    for code, mask in enumerate((dry, normal, wet, fluid)):
        lo, hi = cfg.roughness[REGIONS[code]]
        rough[mask] = lo + (hi - lo) * rnd[mask]

    ior = torch.where(fluid, cfg.ior_fluid + 0.0, cfg.ior_tissue + 0.0) + 0.01 * (rnd - 0.5)
    specular = ((ior - 1) / (ior + 1)).square() / 0.04  # the shading model uses F0 = 0.04 * specular (metalness 0)

    # albedo: palette mixed by low-frequency fields, mottling, then two scales of dark vessels along Worley cell borders
    pal = torch.tensor(PALETTE, device=dev)[torch.randperm(len(PALETTE), generator=g, device=dev)[: cfg.palette_size]]
    w = torch.stack([noise.fbm(verts * cfg.base_scale, s + 21 + i, octaves=4) for i in range(cfg.palette_size)], 1)
    w = torch.softmax(3.0 * (w - w.mean(1, keepdim=True)), 1)
    albedo = w @ pal
    albedo = albedo * (0.85 + 0.30 * noise.fbm(verts * cfg.mottle_scale, s + 31, octaves=4))[:, None]
    warp = verts * 1.0
    for c in range(3):
        warp[:, c] = warp[:, c] + 0.25 * (noise.fbm(verts * 2.0, s + 51 + c, octaves=3) - 0.5)
    vessel = torch.zeros(verts.shape[0], device=dev)
    for i, (scale, width) in enumerate(cfg.vessel_scales):
        f1, f2, _ = noise.worley(warp * scale, s + 61 + i)
        vessel = torch.maximum(vessel, noise.smoothstep(width, 0.0, f2 - f1))
    albedo = albedo * (1 - cfg.vessel_strength * vessel)[:, None] + torch.tensor(VESSEL_RGB, device=dev) * (cfg.vessel_strength * vessel)[:, None]
    albedo = albedo * (1 - 0.12 * (region >= 2)).clamp(0.02, 0.95)[:, None]

    out = dict(
        albedo=albedo.cpu().numpy().astype(np.float32),
        roughness=rough[:, None].cpu().numpy(),
        specular=specular[:, None].cpu().numpy(),
        metalness=torch.zeros_like(rough)[:, None].cpu().numpy(),
        region=region.cpu().numpy(),
    )
    return out
