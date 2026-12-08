"""Pinhole camera and the camera paths.

Conventions: camera axes are OpenCV (x right, y down, z forward); ``c2w`` is the 4x4 camera-to-world pose; the
projection is x_n = (fx X / Z + cx) / W * 2 - 1, y_n = (fy Y / Z + cy) / H * 2 - 1 in nvdiffrast clip space, where
row 0 of the rasterised tensor is clip y = -1, so pixel (i, j) has its centre at (u, v) = (j + 0.5, i + 0.5).

Paths (``path``), all looking at a target point:
- orbit     v1: the azimuth sweeps by ``sweep_deg`` while the distance grows geometrically from ``dist[0]`` to ``dist[1]``.
- video     the distance drifts slowly from ``dist[0]`` to ``dist[1]`` while the viewing direction sways about the
            start direction: azimuth +- ``sway_deg`` with a period of ``period`` frames, elevation +- 0.6 ``sway_deg``
            with an incommensurate period, and the target point drifts by a few per cent of the model radius.  With
            the defaults (15 degrees, 120 frames) every frame has a neighbour at least 15 degrees away within 60
            frames, and consecutive frames up to 0.9 degrees apart: what a steady hand gives.
- approach  the direction is fixed and the distance shrinks geometrically from ``dist[0]`` to ``dist[1]``.  The
            coaxial highlight stays on the same surface points while its size and its ratio to the diffuse change
            with the distance: the worst case for multiple views.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

PATHS = ("orbit", "video", "approach")


def intrinsics(w, h, fov_deg, cx=None, cy=None):
    f = (w / 2) / math.tan(math.radians(fov_deg) / 2)
    return torch.tensor(
        [
            [f, 0.0, w / 2 if cx is None else cx],
            [0.0, f, h / 2 if cy is None else cy],
            [0.0, 0.0, 1.0],
        ]
    )


def orbit_basis(rng):
    """Random orthonormal frame (a, b, u): the camera moves in the plane spanned by a, b, around axis u."""
    q, _ = torch.linalg.qr(torch.from_numpy(rng.standard_normal((3, 3))).float())
    return q[:, 0], q[:, 1], q[:, 2]


def _look_at(c, target, up, roll_deg):
    """c2w of a camera at c looking at target: x as close to up as a right-handed frame allows, then rolled."""
    z = F.normalize(target - c, dim=0)
    x = F.normalize(torch.linalg.cross(z, up), dim=0)
    y = torch.linalg.cross(z, x)
    c_roll, s_roll = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    x, y = c_roll * x + s_roll * y, -s_roll * x + c_roll * y
    c2w = torch.eye(4)
    c2w[:3, :3], c2w[:3, 3] = torch.stack([x, y, z], 1), c
    return c2w


def path(kind, n, basis, start_deg, sweep_deg=90.0, elev_deg=(0.0, 0.0), dist=(2.0, 8.0), roll_deg=0.0, target=(0, 0, 0),
         sway_deg=15.0, period=120.0, drift=0.06, seed=0):
    """The poses of one camera path: dicts with ``c2w``, ``theta_deg``, ``elev_deg``, ``dist``, ``target``.

    theta is measured in the plane spanned by a and b, from a; elev is the angle out of that plane towards u; ``dist``
    is the distance to the target point.  ``sweep_deg`` and ``elev_deg`` (linear from the first value to the second)
    belong to the orbit path; ``sway_deg``, ``period`` and ``drift`` to the video path.
    """
    if kind not in PATHS:
        raise KeyError(f"unknown camera path {kind!r}; choose from {PATHS}")
    a, b, u = basis
    start = torch.tensor(target, dtype=torch.float32)
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * math.pi, 5)
    poses = []
    for k in range(n):
        t = k / max(n - 1, 1)
        tgt = start
        if kind == "orbit":
            th = math.radians(start_deg + sweep_deg * t)
            el = math.radians(elev_deg[0] + (elev_deg[1] - elev_deg[0]) * t)
        elif kind == "approach":
            th, el = math.radians(start_deg), math.radians(elev_deg[0])
        else:
            # incommensurate periods: the sway never repeats itself along the path
            th = math.radians(start_deg + sway_deg * math.sin(2 * math.pi * k / period + phase[0]))
            el = math.radians(elev_deg[0] + 0.6 * sway_deg * math.sin(2 * math.pi * k / (period * 1.37) + phase[1]))
            tgt = start + drift * torch.tensor(
                [math.sin(2 * math.pi * k / 97.0 + phase[2]), math.sin(2 * math.pi * k / 131.0 + phase[3]), math.sin(2 * math.pi * k / 113.0 + phase[4])],
                dtype=torch.float32,
            )
        d = dist[0] * (dist[1] / dist[0]) ** t
        c = tgt + d * (math.cos(el) * (math.cos(th) * a + math.sin(th) * b) + math.sin(el) * u)
        poses.append(dict(c2w=_look_at(c, tgt, u, roll_deg), theta_deg=math.degrees(th), elev_deg=math.degrees(el), dist=d, target=tgt.tolist()))
    return poses


def trajectory(n, basis, start_deg, sweep_deg=90.0, elev_deg=(0.0, 0.0), dist=(2.0, 8.0), roll_deg=0.0, target=(0, 0, 0)):
    """The orbit path with v1's signature."""
    return path("orbit", n, basis, start_deg, sweep_deg, elev_deg, dist, roll_deg, target)


def relative(prev, cur):
    """The pose of camera ``cur`` in the frame of camera ``prev``: a rotation ``R`` (3, 3) and a translation ``t`` (3,)
    with x_prev = R x_cur + t, i.e. c2w_cur = c2w_prev @ [[R, t], [0, 1]] - ``t`` is the current camera centre in
    the previous camera frame."""
    r0, r1, t0, t1 = prev["c2w"][:3, :3], cur["c2w"][:3, :3], prev["c2w"][:3, 3], cur["c2w"][:3, 3]
    return dict(t=(r0.t() @ (t1 - t0)).tolist(), R=(r0.t() @ r1).tolist())


def angular_distance(p0, p1, point):
    """Angle (degrees) between the directions from a world point to the camera centres of two poses: the change of
    viewpoint of a surface point at ``point``."""
    v0, v1 = p0["c2w"][:3, 3] - point, p1["c2w"][:3, 3] - point
    return math.degrees(math.acos(float((torch.dot(v0, v1) / (v0.norm() * v1.norm())).clamp(-1, 1))))
