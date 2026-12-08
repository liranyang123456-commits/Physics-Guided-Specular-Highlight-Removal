"""Scene catalogue and construction: geometry (unit bounding radius) plus per-vertex materials.

v2: one more source mesh (a reconstructed lumen surface of the C3VD cecum phantom) and an optional smooth deformation
of the source mesh (`DeformConfig`), cached per seed like the geometry.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch

from . import material as mat
from . import mesh

C3VD = "/mnt/e/World_Agent_Enoscopy/datasets/C3VD"
CATALOG = {
    "cecum": (C3VD + "/cecum_mold/cecum_mold/cecum_mold_core.stl", "colon phantom mould, cecum"),
    "descending": (C3VD + "/desc_mold/desc_mold/desc_mold_core.stl", "colon phantom mould, descending"),
    "sigmoid": (C3VD + "/sigmoid_mold/sigmoid_mold/sigmoid_mold_core.stl", "colon phantom mould, sigmoid"),
    "transverse": (C3VD + "/trans_mold/trans_mold/trans_mold_core.stl", "colon phantom mould, transverse"),
    "sigmoid2": (C3VD + "/c2_sigmoid/c2_sigmoid/c2_sigmoid_core.stl", "colon phantom, sigmoid (c2)"),
    "rectum": (C3VD + "/c1_rectum/c1_rectum/c1_rectum_core.stl", "colon phantom, rectum (c1)"),
    "cecum2": (C3VD + "/cecum_t1_a/cecum_t1_a/coverage_mesh.obj", "colon phantom reconstruction, cecum (the lumen surface)"),
}
TUBE = ("procedural tube", "open tube with haustra-like folds")


@dataclass
class Scene:
    verts: np.ndarray  # (V, 3) float32, world frame, bounding radius 1
    normals: np.ndarray  # (V, 3)
    faces: np.ndarray  # (F', 3) int64; reversed copies appended when two-sided
    face_id: np.ndarray  # (F,) object id per original face; objects start at 1, 0 is background
    albedo: np.ndarray  # (V, 3)
    roughness: np.ndarray  # (V, 1)
    specular: np.ndarray  # (V, 1)
    metalness: np.ndarray  # (V, 1)
    region: np.ndarray  # (V,) uint8, 0 dry / 1 normal / 2 wet / 3 fluid
    source: str
    radius: float  # bounding radius of the source mesh in its own units (mm for C3VD)
    meta: dict


def geometry(kind, seed, cache_dir=None, deform: mesh.DeformConfig | None = None):
    """(verts, normals, faces, radius, source): loaded from the catalogue or made procedurally, PCA-aligned, and
    (v2) deformed by `deform` when one is given."""
    from pathlib import Path

    tag = "" if deform is None else f"_d{deform.seed}"
    cache = Path(cache_dir) / f"{kind}_{seed}{tag}.npz" if cache_dir else None
    if cache is not None and cache.exists():
        z = np.load(cache)
        return z["verts"], z["normals"], z["faces"], float(z["radius"]), str(z["source"])
    rng = np.random.default_rng(seed)
    if kind == "tube":
        v, f, n = mesh.tube(seed=seed)
        source = TUBE[0]
    elif kind in CATALOG:
        source = CATALOG[kind][0]
        v, f, n = mesh.load(source)
    else:
        raise KeyError(f"unknown scene kind {kind}; choose from {sorted(CATALOG)} or 'tube'")
    rotate = mesh.align_longest_axis(v, rng)
    if deform is not None:
        c = (v.min(0) + v.max(0)) / 2
        radius = float(np.linalg.norm(v - c, axis=1).max())  # of the source mesh, in its own units
        v, n = mesh.deform(v / radius, f, deform)
        v, f, n, _ = mesh.prepare(v, f, n, rotate=rotate)
    else:
        v, f, n, radius = mesh.prepare(v, f, n, rotate=rotate)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, verts=v, normals=n, faces=f, radius=radius, source=source)
    return v, n, f, radius, source


def build(kind, seed, device, cfg: mat.MaterialConfig | None = None, object_id=1, cache_dir=None, deform: mesh.DeformConfig | None = None) -> Scene:
    v, n, f, radius, source = geometry(kind, seed, cache_dir, deform)
    cfg = cfg or mat.MaterialConfig(seed=seed)
    props = mat.make(torch.from_numpy(v).to(device), cfg)
    n_faces = f.shape[0]
    return Scene(
        verts=v,
        normals=n,
        faces=f,
        face_id=np.full(n_faces, object_id, dtype=np.uint8),
        albedo=props["albedo"],
        roughness=props["roughness"],
        specular=props["specular"],
        metalness=props["metalness"],
        region=props["region"],
        source=source,
        radius=radius,
        meta=dict(
            kind=kind,
            description=TUBE[1] if kind == "tube" else CATALOG[kind][1],
            path=None if kind == "tube" else CATALOG[kind][0],
            vertices=int(v.shape[0]),
            radius_mm=float(radius),
            faces=int(n_faces),
            normalised="centred on the bounding-box centre, bounding radius = 1",
            deform=None if deform is None else asdict(deform),
            regions=dict(zip(mat.REGIONS, (int((props["region"] == i).sum()) for i in range(4)))),
        ),
    )


def save_mesh(path, sc: Scene):
    np.savez(
        path,
        verts=sc.verts.astype(np.float32),
        normals=sc.normals.astype(np.float32),
        faces=sc.faces[: sc.face_id.shape[0]].astype(np.int32),
        face_id=sc.face_id,
        albedo=sc.albedo,
        roughness=sc.roughness,
        specular=sc.specular,
        metalness=sc.metalness,
        region=sc.region,
    )
