"""Shapes and procedural materials of the hi-res complex-geometry suite (reviewer item 2).

numpy only at import time (the Mitsuba virtual environment has no torch); the SDF shapes import torch lazily.

Every shape is a triangle mesh in a canonical frame (bounding sphere about the bounding-box centre, radius ``RADIUS``).
Materials are *functions of the 3D position* (``material_fields``), so that exactly the same albedo / roughness / metalness /
specular weight are obtained on the Gaussian centres (renderer of the method, controlled variant) and on the mesh vertices
(independent Mitsuba variant).  The textures are band-limited random-Fourier fields plus a checker / stripe / blotch layer with
spatial frequencies of about 4-18 cycles per unit, i.e. 10-25x higher than the sinusoids (0.3-1 cycle per unit) of the v2 benchmark.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

RADIUS = 0.72                       # bounding-sphere radius of every object (camera orbit radius is 1.65, focal = 0.9 * size)
XIU = Path(r"G:\Physics-Guided-Specular-Highlight-Removal\05_投稿后延伸\mvbrdf_shr_next\baselines_ext\nerfactor_train\third_party\xiuminglib\data\models")
SPOT = Path(r"G:\Physics-Guided-Specular-Highlight-Removal\05_投稿后延伸\mvbrdf_shr_next\baselines_ext\nvdiffrec_train\data\spot\spot.obj")


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# --------------------------------------------------------------------------------------------------------------------------
# meshes
# --------------------------------------------------------------------------------------------------------------------------
def grid_faces(nu: int, nv: int, wrap_u: bool, wrap_v: bool) -> np.ndarray:
    iu = np.arange(nu if wrap_u else nu - 1)
    iv = np.arange(nv if wrap_v else nv - 1)
    I, J = np.meshgrid(iu, iv, indexing="ij")
    I1, J1 = (I + 1) % nu, (J + 1) % nv
    a, b, c, d = I * nv + J, I1 * nv + J, I1 * nv + J1, I * nv + J1
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]).astype(np.int64)


def face_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n


def vertex_normals(V, F):
    fn = face_normals(V, F)                    # area weighted
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def orient_outward(V, F):
    """Flip the winding if the faces point towards the centroid (for star-shaped / tube-like parametric surfaces)."""
    c = V.mean(0)
    fc = V[F].mean(1)
    if (face_normals(V, F) * (fc - c)).sum(1).mean() < 0:
        F = F[:, ::-1].copy()
    return F


def superquadric(e1: float, e2: float, a=(1.0, 1.0, 1.0), nu=900, nv=450):
    eta = np.linspace(-np.pi / 2 + 1e-3, np.pi / 2 - 1e-3, nv)
    om = np.linspace(-np.pi, np.pi, nu, endpoint=False)
    O, E = np.meshgrid(om, eta, indexing="ij")
    f = lambda w, m: np.sign(np.cos(w)) * np.abs(np.cos(w)) ** m
    g = lambda w, m: np.sign(np.sin(w)) * np.abs(np.sin(w)) ** m
    P = np.stack([a[0] * f(E, e1) * f(O, e2), a[1] * g(E, e1), a[2] * f(E, e1) * g(O, e2)], -1)
    V = P.reshape(-1, 3)
    F = orient_outward(V, grid_faces(nu, nv, True, False))
    return V, F


def radial_surface(radius_fn, nu=1000, nv=500):
    """Star-shaped surface r(u), u on the unit sphere."""
    th = np.linspace(1e-3, np.pi - 1e-3, nv)
    ph = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    PH, TH = np.meshgrid(ph, th, indexing="ij")
    u = np.stack([np.sin(TH) * np.cos(PH), np.cos(TH), np.sin(TH) * np.sin(PH)], -1)
    r = radius_fn(u.reshape(-1, 3)).reshape(u.shape[:2])
    V = (u * r[..., None]).reshape(-1, 3)
    F = orient_outward(V, grid_faces(nu, nv, True, False))
    return V, F


def lobed(seed=3, n_lobes=6):
    rng = np.random.RandomState(seed)
    c = rng.normal(size=(n_lobes, 3))
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    amp, wid = rng.uniform(0.40, 0.70, n_lobes), rng.uniform(0.30, 0.55, n_lobes)

    def r(u):
        out = np.full(len(u), 0.42)
        for j in range(n_lobes):
            ang = np.arccos(np.clip(u @ c[j], -1, 1))
            out += amp[j] * np.exp(-(ang / wid[j]) ** 2)
        return out
    return radial_surface(r)


def rff_dirs(rng, n, kmin, kmax):
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d * (rng.uniform(kmin, kmax, n) * 2 * np.pi)[:, None], rng.uniform(0, 2 * np.pi, n)


def noisy_sphere(seed=5):
    rng = np.random.RandomState(seed)
    octaves = [(1.0, 0.55), (2.2, 0.32), (4.5, 0.18), (9.0, 0.09)]       # (cycles per unit of u, amplitude)
    banks = [rff_dirs(rng, 24, f * 0.8, f * 1.25) + (a,) for f, a in octaves]

    def r(u):
        h = 0.0
        for k, ph, a in banks:
            h = h + a * np.cos(u @ k.T + ph).sum(1) / math.sqrt(12.0)
        return 0.50 * (1 + 0.42 * np.tanh(h))
    return radial_surface(r, nu=1200, nv=600)


def tube(curve_fn, radius: float, nt=5000, nv=48):
    t = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    C = curve_fn(t)
    T = np.roll(C, -1, 0) - np.roll(C, 1, 0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    dT = np.roll(T, -1, 0) - np.roll(T, 1, 0)
    N = dT - (dT * T).sum(1, keepdims=True) * T
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    B = np.cross(T, N)
    v = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    ring = np.cos(v)[None, :, None] * N[:, None, :] + np.sin(v)[None, :, None] * B[:, None, :]
    V = (C[:, None, :] + radius * ring).reshape(-1, 3)
    F = orient_outward(V, grid_faces(nt, nv, True, True))
    return V, F


def trefoil():
    return tube(lambda t: 0.25 * np.stack([np.sin(t) + 2 * np.sin(2 * t), np.cos(t) - 2 * np.cos(2 * t), -np.sin(3 * t)], -1), 0.105)


def torus_knot(p=2, q=5):
    def c(t):
        r = np.cos(q * t) + 2.0
        return 0.25 * np.stack([r * np.cos(p * t), r * np.sin(p * t), -np.sin(q * t)], -1)
    return tube(c, 0.052, nt=9000)


# ---- SDF shapes (torch, marching cubes) -----------------------------------------------------------------------------------
def _clamp(x, a, b):
    import torch
    return torch.minimum(torch.maximum(x, torch.as_tensor(a, dtype=x.dtype, device=x.device)), torch.as_tensor(b, dtype=x.dtype, device=x.device))


def _box(p, b):
    import torch
    q = p.abs() - torch.as_tensor(b, dtype=p.dtype, device=p.device)
    return torch.linalg.norm(torch.clamp(q, min=0), dim=-1) + torch.clamp(q.max(-1).values, max=0)


def _smin(a, b, k):
    import torch
    h = torch.clamp(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def sdf_gear(p, n_teeth=15):
    import torch
    x, y, z = p.unbind(-1)
    rho, th = torch.sqrt(x * x + y * y), torch.atan2(y, x)
    prof = torch.clamp((torch.cos(n_teeth * th) + 0.25) / 0.5, 0, 1)
    prof = prof * prof * (3 - 2 * prof)
    d = 0.8 * (rho - (0.60 + 0.105 * prof))
    d = torch.maximum(d, z.abs() - 0.085)
    for k in range(5):                                           # lightening holes
        cx, cy = 0.405 * math.cos(2 * math.pi * k / 5 + 0.3), 0.405 * math.sin(2 * math.pi * k / 5 + 0.3)
        d = torch.maximum(d, -(torch.sqrt((x - cx) ** 2 + (y - cy) ** 2) - 0.10))
    d = torch.maximum(d, -(rho - 0.15))                          # bore
    hub = torch.maximum(torch.maximum(rho - 0.27, z.abs() - 0.17), -(rho - 0.15))
    keyway = torch.maximum(_box(torch.stack([x - 0.15, y, z], -1), (0.05, 0.035, 0.4)), 0 * x)
    d = torch.minimum(d, hub)
    d = torch.maximum(d, -keyway)
    return d - 0.004


def sdf_bolt(p, pitch=0.095):
    import torch
    x, y, z = p.unbind(-1)
    rho, th = torch.sqrt(x * x + y * y), torch.atan2(y, x)
    kx, ky, kz = -0.8660254, 0.5, 0.57735                         # regular hexagon, inradius 0.34
    px, py = x.abs(), y.abs()
    dot = torch.clamp(kx * px + ky * py, max=0)
    px, py = px - 2 * dot * kx, py - 2 * dot * ky
    px = px - torch.clamp(px, -kz * 0.34, kz * 0.34)
    py = py - 0.34
    hexd = torch.sqrt(px * px + py * py) * torch.sign(py)
    head = torch.maximum(hexd, (z - 0.33).abs() - 0.14)
    head = torch.maximum(head, torch.sqrt(x * x + y * y + (z + 0.02) ** 2) - 0.56)     # chamfered corners
    head = torch.maximum(head, -torch.maximum(_box(torch.stack([x, y, z - 0.47], -1), (0.30, 0.04, 0.07)), 0 * x))   # slot
    phase = z / pitch - th / (2 * math.pi)
    tri = (phase - torch.floor(phase) - 0.5).abs() * 2
    thread = 0.17 + 0.042 * (torch.clamp((tri - 0.25) / 0.5, 0, 1))
    taper = torch.clamp((z + 0.93) / 0.10, 0.45, 1.0)
    shaft = torch.maximum(rho - thread * taper, torch.maximum(-0.95 - z, z - 0.25))
    washer = torch.maximum(rho - 0.43, (z - 0.17).abs() - 0.03)
    return torch.minimum(torch.minimum(head, shaft), washer) - 0.003


def sdf_bracket(p):
    import torch
    x, y, z = p.unbind(-1)
    base = _box(torch.stack([x, y + 0.36, z], -1), (0.62, 0.065, 0.42))
    wall = _box(torch.stack([x + 0.52, y - 0.03, z], -1), (0.075, 0.46, 0.42))
    gusset = torch.maximum(_box(torch.stack([x + 0.30, y + 0.12, z], -1), (0.24, 0.24, 0.04)), (x + 0.45) + (y + 0.30) - 0.50)
    gusset = torch.minimum(gusset, torch.maximum(_box(torch.stack([x + 0.30, y + 0.12, z - 0.30], -1), (0.24, 0.24, 0.04)), (x + 0.45) + (y + 0.30) - 0.50))
    d = _smin(_smin(base, wall, 0.07), gusset, 0.03)
    for sx, sz in ((0.15, 0.27), (0.15, -0.27), (0.45, 0.27), (0.45, -0.27)):
        d = torch.maximum(d, -(torch.sqrt((x - sx) ** 2 + (z - sz) ** 2) - 0.065))          # vertical holes in the base
    for sy, sz in ((0.2, 0.22), (0.2, -0.22), (-0.1, 0.0)):
        d = torch.maximum(d, -(torch.sqrt((y - sy) ** 2 + (z - sz) ** 2) - 0.085) + 0 * x)  # holes through the wall (axis x) ...
    slot = _box(torch.stack([x - 0.30, y + 0.36, z], -1), (0.12, 0.2, 0.05))
    d = torch.maximum(d, -slot)
    return d - 0.006


SDF_SHAPES = {"gear": (sdf_gear, 0.78), "bolt": (sdf_bolt, 0.95), "bracket": (sdf_bracket, 0.82)}


def sdf_mesh(name: str, res: int = 384):
    import torch
    from skimage.measure import marching_cubes
    fn, extent = SDF_SHAPES[name]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ax = torch.linspace(-extent, extent, res, device=dev)
    vol = np.empty((res, res, res), np.float32)
    zz, yy = torch.meshgrid(ax, ax, indexing="ij")
    with torch.no_grad():
        for i in range(res):
            pts = torch.stack([torch.full_like(zz, ax[i].item()), zz, yy], -1).reshape(-1, 3)
            vol[i] = fn(pts).reshape(res, res).cpu().numpy()
    dx = float(ax[1] - ax[0])
    V, F, _, _ = marching_cubes(vol, level=0.0, spacing=(dx, dx, dx))
    V = V.astype(np.float32) - extent
    F = orient_outward(V, F.astype(np.int64))
    # SDF-gradient normals
    Vt = torch.from_numpy(V).to(dev)
    eps = 0.6 * dx
    g = torch.stack([fn(Vt + eps * e) - fn(Vt - eps * e) for e in torch.eye(3, device=dev)], -1)
    N = torch.nn.functional.normalize(g, dim=-1).cpu().numpy()
    return V, F, N


def load_real(path: Path, rot=None):
    import trimesh
    m = trimesh.load(str(path), force="mesh", process=False)
    V, F = np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)
    if rot is not None:
        V = V @ rot.T
    return V, F


def rot_axis(axis: str, deg: float):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def subdivide_to(V, F, min_faces: int):
    """Midpoint subdivision until the mesh has at least min_faces faces (for the per-vertex attributes of the Mitsuba variant)."""
    import trimesh
    while len(F) < min_faces:
        V, F = trimesh.remesh.subdivide(V, F)
    return V, F


def normalize(V, rot=None):
    if rot is not None:
        V = V @ rot.T
    lo, hi = V.min(0), V.max(0)
    c = 0.5 * (lo + hi)
    V = V - c
    return V * (RADIUS / np.linalg.norm(V, axis=1).max())


# name -> (builder, display rotation, N_G, hi-res 512 variant?, texture style, texture seed)
def build_shape(name: str):
    """Return V (n,3), F (m,3), N (n,3) in the canonical frame."""
    R = None
    normals = None
    if name == "superq_cube":
        V, F = superquadric(0.28, 0.28, (0.8, 0.7, 0.75)); R = rot_axis("y", 30) @ rot_axis("x", 20)
    elif name == "superq_star":
        V, F = superquadric(2.3, 2.3, (0.8, 0.8, 0.8)); R = rot_axis("x", 25)
    elif name == "trefoil":
        V, F = trefoil(); R = rot_axis("x", 55)
    elif name == "torusknot":
        V, F = torus_knot(2, 5); R = rot_axis("x", 50)
    elif name == "lobed":
        V, F = lobed(3, 6)
    elif name == "noisy":
        V, F = noisy_sphere(5)
    elif name in SDF_SHAPES:
        V, F, normals = sdf_mesh(name, 384 if name != "bracket" else 352)
        R = {"gear": rot_axis("x", 62) @ rot_axis("z", 20), "bolt": rot_axis("y", 35) @ rot_axis("x", -55), "bracket": rot_axis("y", 28) @ rot_axis("x", 15)}[name]
    elif name == "bunny":
        V, F = load_real(XIU / "bunny" / "bun_zipper.ply"); R = rot_axis("y", 20)
    elif name == "armadillo":
        V, F = load_real(XIU / "armadillo.ply"); R = rot_axis("y", 200)
    elif name == "dragon":
        V, F = load_real(XIU / "dragon" / "dragon_vrip_res2.ply"); R = rot_axis("y", 30)
    elif name == "buddha":
        V, F = load_real(XIU / "buddha" / "happy_vrip_res2.ply")
    elif name == "teapot":
        V, F = load_real(XIU / "teapot.obj"); R = rot_axis("y", -30) @ rot_axis("x", 10)
    elif name == "spot":
        V, F = load_real(SPOT); R = rot_axis("y", 25)
    else:
        raise KeyError(name)
    if name in ("bunny", "armadillo", "dragon", "buddha", "teapot", "spot"):
        V, F = subdivide_to(V, F, 250_000)
    V = normalize(np.asarray(V, np.float64), R)
    if normals is not None:
        normals = normals @ (R.T if R is not None else np.eye(3)).T if R is not None else normals
        N = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    else:
        N = vertex_normals(V, F)
    return V.astype(np.float32), F.astype(np.int64), N.astype(np.float32)


# name -> (N_G, make 512 px variant, texture style, seed)
SUITE = {
    "superq_cube": (6000, False, "checker", 11),
    "superq_star": (8000, False, "blotch", 12),
    "trefoil": (14000, True, "stripes", 13),
    "torusknot": (12000, False, "checker", 14),
    "lobed": (10000, False, "noise", 15),
    "noisy": (16000, False, "blotch", 16),
    "gear": (20000, True, "checker", 17),
    "bolt": (16000, False, "stripes", 18),
    "bracket": (14000, False, "noise", 19),
    "bunny": (24000, True, "blotch", 20),
    "teapot": (18000, False, "stripes", 21),
    "armadillo": (30000, True, "noise", 22),
    "dragon": (28000, False, "checker", 23),
    "buddha": (30000, False, "blotch", 24),
    "spot": (20000, False, "noise", 25),
}


# --------------------------------------------------------------------------------------------------------------------------
# procedural materials (functions of the 3D position only)
# --------------------------------------------------------------------------------------------------------------------------
def _rff(P, rng, n, kmin, kmax):
    k, ph = rff_dirs(rng, n, kmin, kmax)
    return np.cos(P @ k.T + ph).sum(1) / math.sqrt(n / 2.0)       # ~ N(0, 1)


def _palette(rng, n):
    cols = []
    for _ in range(n):
        h, s, v = rng.uniform(0, 1), rng.uniform(0.35, 0.95), rng.uniform(0.40, 0.95)
        i, f = int(h * 6) % 6, h * 6 - int(h * 6)
        p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
        cols.append([(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i])
    return np.asarray(cols)


def material_fields(P: np.ndarray, style: str, seed: int) -> dict:
    """Albedo (n,3), roughness (n,1), metalness (n,1), specular weight (n,1), absorption (n,1) at the positions P (n,3)."""
    P = np.asarray(P, np.float64)
    rng = np.random.RandomState(seed)
    pal = _palette(rng, 3)
    rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    Q = P @ rot.T
    if style == "checker":
        f = rng.uniform(4.5, 7.5)
        c = np.sin(2 * np.pi * f * Q[:, 0]) * np.sin(2 * np.pi * f * Q[:, 1]) * np.sin(2 * np.pi * f * Q[:, 2])
        m = smoothstep(-0.05, 0.05, c)[:, None]
        base = pal[0] * (1 - m) + pal[1] * m
    elif style == "stripes":
        f = rng.uniform(5.0, 9.0)
        warp = 0.35 * _rff(P, rng, 12, 0.8, 2.0)
        s = np.sin(2 * np.pi * f * Q[:, 1] + warp * 3.0)
        m = smoothstep(-0.25, 0.25, s)[:, None]
        base = pal[0] * (1 - m) + pal[1] * m
    elif style == "blotch":
        low = _rff(P, rng, 24, 1.5, 4.0)
        m = smoothstep(-0.35, 0.35, low)[:, None]
        m2 = smoothstep(-0.3, 0.3, _rff(P, rng, 24, 3.0, 7.0))[:, None]
        base = pal[0] * (1 - m) + (pal[1] * (1 - m2) + pal[2] * m2) * m
    else:  # "noise": three independent band-limited channels
        base = np.stack([1 / (1 + np.exp(-1.6 * _rff(P, rng, 32, 2.0, 12.0))) for _ in range(3)], -1)
        base = 0.15 + 0.8 * base
    detail = 0.88 + 0.12 * np.tanh(_rff(P, rng, 32, 9.0, 18.0))[:, None]      # fine speckle up to 18 cycles / unit
    albedo = np.clip(base * detail, 0.04, 0.95)
    f_r = _rff(P, rng, 20, 1.2, 4.0)
    rough = 0.06 + 0.38 * smoothstep(-0.3, 0.3, f_r) + 0.03 * np.tanh(_rff(P, rng, 16, 5.0, 12.0))
    f_m = _rff(P, rng, 20, 1.2, 4.0)
    metal = 0.9 * smoothstep(-0.2, 0.2, f_m) * (0.9 + 0.1 * np.tanh(_rff(P, rng, 12, 4.0, 10.0)))
    spec = 0.35 + 0.50 / (1 + np.exp(-_rff(P, rng, 16, 1.0, 5.0)))
    absorb = 0.01 + 0.06 / (1 + np.exp(-_rff(P, rng, 8, 1.0, 4.0)))
    return {"albedo": albedo.astype(np.float32), "roughness": np.clip(rough, 0.04, 0.5)[:, None].astype(np.float32),
            "metalness": np.clip(metal, 0.0, 0.95)[:, None].astype(np.float32), "specular": spec[:, None].astype(np.float32),
            "absorption": absorb[:, None].astype(np.float32)}
