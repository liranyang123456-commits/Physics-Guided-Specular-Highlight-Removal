"""Mesh loading and preparation.  Scenes are normalised: centred on the bounding-box centre, bounding radius = 1.

v2 adds a smooth non-rigid deformation (`deform`) that turns one source mesh into a family of shapes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import trimesh

from . import noise


def load(path):
    """Any format trimesh reads (STL/OBJ/PLY) -> vertices, faces, smooth vertex normals."""
    m = trimesh.load(str(path), force="mesh", process=True)
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    v = np.asarray(m.vertices, dtype=np.float64)
    f = np.asarray(m.faces, dtype=np.int64)
    n = np.asarray(m.vertex_normals, dtype=np.float64)
    return v, f, n


def tube(length=3.0, radius=0.5, nz=260, na=104, seed=0, folds=5):
    """Open colon-like tube: rings of haustra-like folds plus low-frequency radius variation, gently bent."""
    rng = np.random.default_rng(seed)
    z, a = np.linspace(0.0, length, nz), np.linspace(0.0, 2 * np.pi, na, endpoint=False)
    ph = rng.uniform(0, 2 * np.pi, 3)
    Z, A = np.meshgrid(z, a, indexing="ij")
    r = radius * (
        1.0
        + 0.10 * np.sin(2 * np.pi * folds * Z / length + 0.4 * np.sin(3 * A + ph[0]))
        + 0.04 * np.sin(7 * A + 5 * Z / length + ph[1])
        + 0.03 * np.sin(2 * Z / length + ph[2])
    )
    X, Y, Zl = r * np.cos(A), r * np.sin(A), Z - length / 2
    X = X + 0.35 * np.sin(2 * np.pi * Zl / length)
    Y = Y + 0.25 * np.sin(np.pi * Zl / length + ph[0])
    verts = np.stack([X, Y, Zl], -1).reshape(-1, 3)
    idx = np.arange(nz * na).reshape(nz, na)
    quads = np.stack(
        [idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, :-1], idx[1:, 1:], idx[:-1, 1:]], -1
    ).reshape(-1, 3)
    m = trimesh.Trimesh(vertices=verts, faces=quads, process=False)
    m.fix_normals()
    return verts, np.asarray(m.faces, dtype=np.int64), np.asarray(m.vertex_normals, dtype=np.float64)


@dataclass
class DeformConfig:
    seed: int = 0
    strength: float = 0.04  # displacement along the vertex normals, in model radii (a low-frequency field of about +- strength)
    bend_deg: float = 12.0  # the longest axis becomes an arc that turns by this angle over its length
    scale: float = 0.12  # anisotropic stretch of the principal axes, +- fraction


def deform(v, f, cfg: DeformConfig):
    """A smooth non-rigid deformation of a mesh (the identity when all three amplitudes are zero), by `cfg`'s seed:
    an anisotropic stretch along the principal axes, a bend of the longest axis into an arc (cross-sections turn
    progressively), and a low-frequency displacement along the vertex normals.  The folds shift and the lumen narrows
    or widens; which organ it is stays recognisable.  -> vertices (float32) and recomputed unit vertex normals; the
    faces are unchanged."""
    rng = np.random.default_rng(cfg.seed)
    axes = np.linalg.svd(v - v.mean(0), full_matrices=False)[2].T  # columns: principal axes, longest first
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    p = (v - (v.min(0) + v.max(0)) / 2) @ axes
    p = p * (1 + cfg.scale * (2 * rng.random(3) - 1))
    half = max(float(np.abs(p[:, 0]).max()), 1e-6)
    kappa = (1 if rng.random() < 0.5 else -1) * math.tan(math.radians(cfg.bend_deg)) / half  # the bend goes either way
    th = kappa * p[:, 0]
    small = abs(kappa) < 1e-9
    arc = p[:, 0] if small else np.sin(th) / kappa
    sag = np.zeros_like(th) if small else (1 - np.cos(th)) / kappa
    w = np.stack([arc - p[:, 1] * np.sin(th), sag + p[:, 1] * np.cos(th), p[:, 2]], 1) @ axes.T  # back to the source frame
    n = np.asarray(trimesh.Trimesh(vertices=w, faces=f, process=False).vertex_normals)
    amp = noise.fbm(torch.from_numpy(w).float() * 2.0, int(cfg.seed) + 7, octaves=3).numpy() - 0.5
    w = w + (2 * cfg.strength * amp)[:, None] * n
    n = np.asarray(trimesh.Trimesh(vertices=w, faces=f, process=False).vertex_normals)
    return w.astype(np.float32), n.astype(np.float32)


def prepare(v, f, n, rotate=None):
    """Centre, scale to unit bounding radius, optionally rotate (3x3)."""
    c = (v.min(0) + v.max(0)) / 2
    r = float(np.linalg.norm(v - c, axis=1).max())
    v = (v - c) / r
    if rotate is not None:
        v, n = v @ rotate.T, n @ rotate.T
    return v.astype(np.float32), f.astype(np.int64), n.astype(np.float32), r


def align_longest_axis(v, rng):
    """Rotation that puts the longest principal axis on world x, with a random spin about it."""
    axis = np.linalg.svd(v - v.mean(0), full_matrices=False)[2][0]
    axis /= np.linalg.norm(axis)
    up = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = axis
    z = np.cross(x, up) / np.linalg.norm(np.cross(x, up))
    y = np.cross(z, x)
    spin = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(spin), np.sin(spin)
    return np.stack([x, c * y + s * z, -s * y + c * z])
