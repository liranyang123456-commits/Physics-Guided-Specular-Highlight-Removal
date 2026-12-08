"""Simulated camera: white balance, auto-exposure, photon + read noise, vignetting, clipping, sRGB transfer.

Auto-exposure puts the median of the rendered image at `target`, but never exposes so much that the brightest channel
of the specular-free image would clip on more than 0.5 % of the object pixels (after white balance and vignetting,
the 99.5th percentile stays below `headroom`).  The limit is per channel: on reddish tissue the red channel carries
about 1.5 times the luminance, so a luminance-based limit would let it clip.  Exposure is smoothed over time like a
real AE loop and stored per frame, so HDR and RGB inter-convert exactly.

v2: `expose(..., exposure=...)` takes a given exposure instead of the auto-exposure's (the bracket variants of a
station share the exposure of the base frame).  `bloom` (off by default) adds veiling glare: the light that a clipped
highlight scatters in the optics, a blurred copy of the over-range signal.  With bloom on, rgb is no longer the
transfer function of hdr times the camera response alone.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

_LUM = (0.2126, 0.7152, 0.0722)


@dataclass
class SensorConfig:
    target: float = 0.22
    headroom: float = 0.9
    smoothing: float = 0.7  # weight of the previous frame's log exposure
    shot_noise: float = 0.001  # variance per unit signal
    read_noise: float = 0.0015  # standard deviation, in linear display units
    vignetting: float = 0.25  # corner attenuation of a full-frame pinhole image
    wb_strength: float = 0.8  # how much of the illuminant tint the camera white balance removes
    wb_drift: float = 0.05
    mask_threshold: float = 0.04  # highlight mask: specular part above this (linear display units)
    bloom: float = 0.0  # share of the over-range signal that comes back as veiling glare (0 = off)
    bloom_sigma: float = 14.0  # standard deviation of the glare, in pixels


def srgb(x):
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp(min=0).pow(1 / 2.4) - 0.055)


def luminance(x):
    return (x * x.new_tensor(_LUM).view(3, 1, 1)).sum(0)


def _to8(t):
    return (srgb(t.clamp(0, 1)) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()


def _gauss(x, sigma):
    """Separable Gaussian blur with reflected borders; `x` (C, h, w)."""
    r = int(3 * sigma)
    k = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32, device=x.device) ** 2 / (2 * sigma * sigma))
    k = k / k.sum()
    c = x.shape[0]
    x = F.pad(x[None], (r, r, r, r), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    x = F.conv2d(x, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
    return x[0]


class Sensor:
    def __init__(self, cfg: SensorConfig, light_color, seed, device):
        self.cfg = cfg
        self.gen = torch.Generator(device=device).manual_seed(seed)
        color = torch.tensor(light_color, dtype=torch.float32, device=device)
        correct = (color / color.mean()).pow(-cfg.wb_strength)
        drift = 1 + cfg.wb_drift * (2 * torch.rand(3, generator=self.gen, device=device) - 1)
        self.gain = correct * drift
        self.prev_log = None

    def vignette(self, h, w, device):
        y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=device), torch.linspace(-1, 1, w, device=device), indexing="ij")
        return (1 - self.cfg.vignetting * (x.square() + y.square()) / 2).clamp(0.2, 1.0)[None]

    def _exposure(self, hdr, diffuse, valid):
        """The exposure for radiance maps that already carry the white-balance gain, and the vignetting map."""
        vig = self.vignette(*hdr.shape[1:], hdr.device)
        med = luminance(hdr)[valid].median().clamp(min=1e-6)
        brightest = (diffuse * vig).amax(0)[valid]  # brightest channel of the specular-free image, white balance and vignetting included
        cap = self.cfg.headroom / torch.quantile(brightest, 0.995).clamp(min=1e-6)
        s = torch.clamp(self.cfg.target / med, max=cap)
        if self.prev_log is not None:
            s = torch.clamp(torch.exp((1 - self.cfg.smoothing) * s.log() + self.cfg.smoothing * self.prev_log), max=cap)
        return s, vig

    def predict(self, hdr, diffuse, valid):
        """The exposure an image would get now, without advancing the auto-exposure state."""
        g = self.gain.view(3, 1, 1)
        return self._exposure(hdr * g, diffuse * g, valid)[0]

    def expose(self, hdr, diffuse, valid, exposure=None):
        """hdr / diffuse (3, h, w) radiance -> uint8 RGB, uint8 specular-free GT, uint8 highlight mask, exposure.
        With `exposure` (v2) that value is used and the auto-exposure state is left as it was."""
        g = self.gain.view(3, 1, 1)
        h, d = hdr * g, diffuse * g
        if exposure is None:
            s, vig = self._exposure(h, d, valid)
            self.prev_log = s.log()
        else:
            s, vig = torch.tensor(float(exposure), device=h.device, dtype=h.dtype), self.vignette(*h.shape[1:], h.device)
        x, xd = h * s * vig, d * s * vig
        if self.cfg.bloom > 0:
            x = x + self.cfg.bloom * _gauss((x - 1).clamp(min=0), self.cfg.bloom_sigma)
        if self.cfg.shot_noise > 0 or self.cfg.read_noise > 0:
            noise = (x.clamp(min=0) * self.cfg.shot_noise + self.cfg.read_noise**2).sqrt()
            x = x + noise * torch.randn(x.shape, generator=self.gen, device=x.device)
        spec = (h - d) * s
        mask = (spec.amax(0) > self.cfg.mask_threshold) & valid
        rgb, gt = _to8(x), _to8(xd)
        out = (255 * mask).to(torch.uint8)[None].expand(3, -1, -1).permute(1, 2, 0).cpu().numpy()
        return rgb, gt, out, float(s)
