"""Stage 1 of the hi-res complex-geometry suite: triangle meshes and the Gaussian set sampled from their surface.

Runs in the 'kaolin' environment (skimage + torch).  For every shape of ``hires_shapes.SUITE``:
  data/world_benchmark_hires/meshes/<name>.npz     V, F, N  (canonical frame, bounding-sphere radius 0.72)
  data/world_benchmark_hires/gaussians/<name>.npz  the ground-truth Gaussian BRDF field (same keys as gaussian_brdf_gt.npz of the v2
                                                   benchmark: position, scale, quaternion, opacity, normal, albedo, specular,
                                                   roughness, metalness, absorption) + base_color (the texture before the diffuse
                                                   energy weight) + area / n_surface_samples

The Gaussians are blue-noise surface samples (farthest-point sampling of 6x oversampled area-uniform points), flat disks
(sigma_tangent = 0.7 d, sigma_normal = 0.2 d, d = mean distance to the 3 nearest neighbours) whose z axis is the surface normal.

    python scripts/hires_make_scenes.py [--shapes gear bunny ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import hires_shapes as hs  # noqa: E402

DATA = ROOT / "data" / "world_benchmark_hires"
OPACITY = 2.8                      # logit, as in generate_world_benchmark.make_scene


def fps(points: torch.Tensor, n: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device=points.device).manual_seed(seed)
    first = int(torch.randint(0, len(points), (1,), generator=g, device=points.device))
    chosen = torch.empty(n, dtype=torch.long, device=points.device)
    dist = torch.full((len(points),), float("inf"), device=points.device)
    idx = first
    for i in range(n):
        chosen[i] = idx
        dist = torch.minimum(dist, (points - points[idx]).square().sum(-1))
        idx = int(dist.argmax())
    return chosen


def sample_surface(V, F, N, n_samples: int, seed: int, dev):
    Vt, Ft, Nt = torch.from_numpy(V).to(dev), torch.from_numpy(F).to(dev), torch.from_numpy(N).to(dev)
    tri = Vt[Ft]
    area = 0.5 * torch.linalg.norm(torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1), dim=-1)
    g = torch.Generator(device=dev).manual_seed(seed)
    fid = torch.multinomial(area / area.sum(), n_samples, replacement=True, generator=g)
    u = torch.rand(n_samples, 2, generator=g, device=dev)
    flip = u.sum(-1) > 1
    u = torch.where(flip[:, None], 1 - u, u)
    w = torch.stack([1 - u.sum(-1), u[:, 0], u[:, 1]], -1)
    P = (tri[fid] * w[..., None]).sum(1)
    nrm = torch.nn.functional.normalize((Nt[Ft[fid]] * w[..., None]).sum(1), dim=-1)
    return P, nrm, float(area.sum())


def make_gaussians(name: str, V, F, N):
    n_g, _, style, seed = hs.SUITE[name]
    dev = torch.device("cuda")
    P, nrm, area = sample_surface(V, F, N, 6 * n_g, seed, dev)
    keep = fps(P, n_g, seed)
    P, nrm = P[keep], nrm[keep]
    d = torch.cdist(P, P)
    d.fill_diagonal_(float("inf"))
    nn_d = d.topk(3, largest=False).values.mean(1)
    del d
    ref = torch.zeros_like(nrm)
    ref[:, 1] = 1
    alt = torch.zeros_like(nrm)
    alt[:, 0] = 1
    ref = torch.where((nrm * ref).sum(-1, keepdim=True).abs() > 0.9, alt, ref)
    t1 = torch.nn.functional.normalize(torch.cross(nrm, ref, dim=-1), dim=-1)
    t2 = torch.cross(nrm, t1, dim=-1)
    Rm = torch.stack([t1, t2, nrm], dim=-1).cpu().numpy().astype(np.float64)          # columns = local axes, det = +1
    q = Rotation.from_matrix(Rm).as_quat()                                              # (x, y, z, w)
    quat = np.concatenate([q[:, 3:], q[:, :3]], 1).astype(np.float32)                  # (w, x, y, z)
    nn_d = nn_d.cpu().numpy()
    scale = np.stack([0.7 * nn_d, 0.7 * nn_d, 0.2 * nn_d], 1).astype(np.float32)
    P = P.cpu().numpy().astype(np.float32)
    mat = hs.material_fields(P, style, seed)
    spec, absorb = mat["specular"], mat["absorption"]
    diffuse = np.clip(1 - spec - absorb, 0.15, None)
    budget = np.concatenate([diffuse, spec, absorb], 1)
    budget = budget / budget.sum(1, keepdims=True)
    arrays = {
        "position": P, "scale": scale, "quaternion": quat, "opacity": np.full((n_g, 1), 1 / (1 + np.exp(-OPACITY)), np.float32),
        "normal": nrm.cpu().numpy().astype(np.float32),
        "albedo": (mat["albedo"] * budget[:, :1]).astype(np.float32), "specular": budget[:, 1:2].astype(np.float32),
        "roughness": mat["roughness"], "metalness": mat["metalness"], "absorption": budget[:, 2:3].astype(np.float32),
        "base_color": mat["albedo"], "diffuse_weight": budget[:, :1].astype(np.float32),
        "area": np.float32(area), "mean_nn_distance": np.float32(nn_d.mean()),
    }
    return arrays


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shapes", nargs="*", default=list(hs.SUITE))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    (DATA / "meshes").mkdir(parents=True, exist_ok=True)
    (DATA / "gaussians").mkdir(parents=True, exist_ok=True)
    report = {}
    for name in args.shapes:
        t0 = time.time()
        mpath, gpath = DATA / "meshes" / f"{name}.npz", DATA / "gaussians" / f"{name}.npz"
        if mpath.exists() and gpath.exists() and not args.force:
            print(f"{name}: exists, skipped", flush=True)
            continue
        V, F, N = hs.build_shape(name)
        np.savez(mpath, V=V, F=F.astype(np.int32), N=N)
        arrays = make_gaussians(name, V, F, N)
        np.savez(gpath, **arrays)
        report[name] = {"n_vertices": int(len(V)), "n_faces": int(len(F)), "n_gaussians": int(len(arrays["position"])),
                        "area": float(arrays["area"]), "mean_nn_distance": float(arrays["mean_nn_distance"]),
                        "bbox": [float(x) for x in (V.max(0) - V.min(0))], "seconds": round(time.time() - t0, 1)}
        print(name, json.dumps(report[name]), flush=True)
    if report:
        out = DATA / "meshes" / "build_report.json"
        old = json.loads(out.read_text()) if out.exists() else {}
        old.update(report)
        out.write_text(json.dumps(old, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
