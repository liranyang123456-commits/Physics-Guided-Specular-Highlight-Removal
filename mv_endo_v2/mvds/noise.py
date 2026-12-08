"""Procedural 3-D noise evaluated at unstructured points (mesh vertices) on the GPU: value-noise fbm and Worley F1/F2."""
import torch

_MASK = 0xFFFFFFFF


def _hash(x, y, z, seed):
    """32-bit integer hash of three integer coordinates."""
    h = (x * 0x8DA6B343 + y * 0xD8163841 + z * 0xCB1AB31F + int(seed) * 0x9E3779B9) & _MASK
    h = ((h ^ (h >> 16)) * 0x7FEB352D) & _MASK
    h = (h ^ (h >> 15)) & _MASK
    h = (h * 0x846CA68B) & _MASK
    return h ^ (h >> 16)


def _rand3(cell, seed):
    return torch.stack([_hash(cell[:, 0], cell[:, 1], cell[:, 2], seed + k) for k in range(3)], 1).float() * (1.0 / 4294967296.0)


def value_noise(p, seed):
    i = torch.floor(p)
    f = p - i
    i = i.long()
    w = f * f * f * (f * (f * 6 - 15) + 10)
    out = torch.zeros(p.shape[0], device=p.device)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                c = _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed).float() * (1.0 / 4294967296.0)
                wt = (w[:, 0] if dx else 1 - w[:, 0]) * (w[:, 1] if dy else 1 - w[:, 1]) * (w[:, 2] if dz else 1 - w[:, 2])
                out = out + c * wt
    return out


def fbm(p, seed, octaves=4, lacunarity=2.0, gain=0.5):
    total, amp, norm, q = torch.zeros(p.shape[0], device=p.device), 1.0, 0.0, p
    for k in range(octaves):
        total = total + amp * value_noise(q, seed + 101 * k)
        norm += amp
        amp *= gain
        q = q * lacunarity
    return total / norm


def worley(p, seed):
    """Distance to the nearest (F1) and second nearest (F2) jittered-grid feature point, and the nearest cell's hash."""
    i = torch.floor(p).long()
    f = p - i
    d1 = torch.full((p.shape[0],), float("inf"), device=p.device)
    d2 = torch.full_like(d1, float("inf"))
    who = torch.zeros(p.shape[0], dtype=torch.long, device=p.device)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                off = torch.tensor([dx, dy, dz], device=p.device)
                cell = i + off
                diff = (off.float() + 0.1 + 0.8 * _rand3(cell, seed)) - f
                d = diff.norm(dim=1)
                better = d < d1
                d2 = torch.where(better, d1, torch.minimum(d2, d))
                who = torch.where(better, _hash(cell[:, 0], cell[:, 1], cell[:, 2], seed + 7), who)
                d1 = torch.where(better, d, d1)
    return d1, d2, who


def smoothstep(edge0, edge1, x):
    t = ((x - edge0) / (edge1 - edge0)).clamp(0, 1)
    return t * t * (3 - 2 * t)
