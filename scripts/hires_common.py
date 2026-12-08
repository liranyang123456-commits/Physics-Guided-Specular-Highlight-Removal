"""Shared helpers of the hi-res suite (cameras, lights, ground-truth field, metrics, py3.9 shim).

Import this module BEFORE any ``mvbrdf_shr`` import: the repo uses ``@dataclass(slots=True)`` (Python >= 3.10) while the only
environment with gsplat ('vggt') runs Python 3.9; the shim drops the ``slots`` keyword (memory layout only, no behavioural change).
"""
from __future__ import annotations

import dataclasses
import math
import os
import sys
from pathlib import Path

if sys.version_info < (3, 10):
    _dataclass = dataclasses.dataclass

    def _dataclass_no_slots(*args, **kwargs):
        kwargs.pop("slots", None)
        return _dataclass(*args, **kwargs)

    dataclasses.dataclass = _dataclass_no_slots

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.cpp_extension

torch.utils.cpp_extension.SUBPROCESS_DECODE_ARGS = ("utf-8", "ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
DATA = ROOT / "data" / "world_benchmark_hires"
OUT = Path(r"G:\Physics-Guided-Specular-Highlight-Removal\04_实验结果\论文实验输出\v3_reviewer\item2_hires")

from mvbrdf_shr.world.camera import PerspectiveCamera  # noqa: E402
from mvbrdf_shr.world.lighting import WorldLight  # noqa: E402
from mvbrdf_shr.world.scene import GaussianBRDFField  # noqa: E402

N_VIEWS = 24
HOLDOUT_STRIDE = 6          # holdout views {0, 6, 12, 18}: 4 of 24 never used in optimisation
CAMERA_RADIUS = 1.65


def look_at(position: torch.Tensor) -> torch.Tensor:
    forward = F.normalize(-position, dim=0)
    up_hint = torch.tensor([0.0, -1.0, 0.0], device=position.device)
    right = F.normalize(torch.cross(forward, up_hint, dim=0), dim=0)
    down = F.normalize(torch.cross(forward, right, dim=0), dim=0)
    c2w = torch.eye(4, device=position.device)
    c2w[:3, :3] = torch.stack([right, down, forward], dim=1)
    c2w[:3, 3] = position
    return c2w


def intrinsics(size: int, device) -> torch.Tensor:
    focal = size * 0.9
    return torch.tensor([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]], device=device)


def view_camera_and_light(seed: int, view: int, n_views: int, size: int, K: torch.Tensor, device, intensity_scale: float = 1.0):
    """Orbit with elevation changes (-17 deg .. +40 deg); the lighting model is that of generate_world_benchmark.view_camera_and_light
    (directional light at the camera's mirror direction + constant SH ambient)."""
    angle = 2 * math.pi * view / n_views
    elevation = 0.20 + 0.50 * math.sin(angle * 1.7 + seed)
    camera_position = torch.tensor([CAMERA_RADIUS * math.cos(elevation) * math.cos(angle), CAMERA_RADIUS * math.sin(elevation),
                                    CAMERA_RADIUS * math.cos(elevation) * math.sin(angle)], device=device)
    c2w = look_at(camera_position)
    camera = PerspectiveCamera(K, c2w, size, size, view)
    light_angle = angle + 0.18 * math.sin(view * 1.7 + seed)
    light = WorldLight(
        env_sh=torch.cat([torch.full((1, 3), 0.35 + 0.2 * (seed % 5) / 4, device=device), torch.zeros(8, 3, device=device)]),
        direction=F.normalize(camera_position, dim=0),
        intensity=torch.tensor([intensity_scale * (12.0 + 8.0 * (0.5 + 0.5 * math.sin(view * 1.31)))], device=device),
        color=torch.tensor([1.0, 0.82 + 0.18 * ((seed + view) % 2), 0.78 + 0.22 * (view % 3) / 2], device=device),
        position=torch.stack([torch.tensor(2.2 * math.cos(light_angle), device=device), camera_position[1] - 0.2,
                              torch.tensor(2.2 * math.sin(light_angle), device=device)]),
        point_weight=torch.tensor([0.0], device=device),
    )
    return camera, light, c2w


def load_gt_field(path: Path, device) -> GaussianBRDFField:
    arr = np.load(path)
    pos = torch.from_numpy(arr["position"]).float().to(device)
    scene = GaussianBRDFField(pos, None, initial_scale=0.02).to(device)
    scene.initialize_from_npz(str(path), mode="oracle")
    return scene


def psnr_t(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    d = (pred.clamp(0, 1) - target.clamp(0, 1)).square().mean(0)
    mse = d.mean() if mask is None else d[mask].mean()
    return float(-10 * torch.log10(mse.clamp(min=1e-12)))


def ssim_t(pred: torch.Tensor, target: torch.Tensor) -> float:
    """11x11 box-window SSIM of scripts/eval_world_ablation.py (the paper's metric)."""
    pred = pred.float().clamp(0, 1).unsqueeze(0)
    target = target.float().clamp(0, 1).unsqueeze(0)
    pred = F.pad(pred, (5, 5, 5, 5), mode="reflect")
    target = F.pad(target, (5, 5, 5, 5), mode="reflect")
    mp, mt = F.avg_pool2d(pred, 11, 1), F.avg_pool2d(target, 11, 1)
    vp = F.avg_pool2d(pred.square(), 11, 1) - mp.square()
    vt = F.avg_pool2d(target.square(), 11, 1) - mt.square()
    cov = F.avg_pool2d(pred * target, 11, 1) - mp * mt
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    score = ((2 * mp * mt + c1) * (2 * cov + c2)) / ((mp.square() + mt.square() + c1) * (vp + vt + c2) + 1e-12)
    return float(score.mean())
