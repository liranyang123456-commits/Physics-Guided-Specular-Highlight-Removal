"""Self-test of the generator's conventions and physics (needs no dataset).

1. image orientation (x right, y down), pixel-centre convention, camera-space depth;
2. back faces are rasterised (nvdiffrast does not cull) and the nearest surface wins: sphere seen from outside / inside;
3. a unit sphere lit by a coaxial point light: diffuse and GGX specular at the centre pixel against closed forms;
4. the orbit trajectory follows the geometric distance law.

Run (WSL, after ``source env.sh``):  python -I -u selftest.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvds import camera, io, light, render, scene as scene_mod  # noqa: E402


def make_scene(verts, faces, normals, albedo, roughness, specular):
    v, f, n = np.asarray(verts, np.float32), np.asarray(faces, np.int64), np.asarray(normals, np.float32)
    albedo = np.asarray(albedo, np.float32).reshape(-1, 3)
    return scene_mod.Scene(
        verts=v,
        normals=n,
        faces=f,
        face_id=np.ones(f.shape[0], np.uint8),
        albedo=albedo,
        roughness=np.full((len(albedo), 1), roughness, np.float32),
        specular=np.full((len(albedo), 1), specular, np.float32),
        metalness=np.zeros((len(albedo), 1), np.float32),
        region=np.zeros(len(albedo), np.uint8),
        source="selftest",
        radius=1.0,
        meta={},
    )


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    return bool(ok)


def main():
    dev = torch.device("cuda")
    ok = True
    # ---- 1. one triangle at depth 2, FOV 90 (fx = 32): u = 32 + 16 x.  Vertices are placed so that the centre sample
    #      of pixel (23, 23) lies just inside corner A (red), (23, 40) just inside corner B (green), (40, 23) just
    #      inside corner C (blue); A is top-left, B top-right, C bottom-left in the image.
    px = lambda u: (u - 32) / 16  # noqa: E731
    verts = [[px(23.25), px(23.25), 2.0], [px(41.0), px(23.25), 2.0], [px(23.25), px(41.0), 2.0]]
    sc = make_scene(verts, [[0, 1, 2]], [[0, 0, -1]] * 3, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], 0.5, 1.0)
    r = render.MeshRenderer(sc, dev)
    c2w, K = torch.eye(4, device=dev), camera.intrinsics(64, 64, 90).to(dev)
    gb = r.gbuffer(c2w, K, 64, 64)
    for c, want in enumerate(((23, 23), (23, 40), (40, 23))):
        pos = tuple(int(x) for x in torch.nonzero(gb["bary"][c] == gb["bary"][c].max())[0])
        ok &= check(f"vertex {c} lands on the expected pixel", pos == want, f"argmax bary at {pos}, expected {want}")
    ok &= check("camera-space depth", abs(float(gb["depth"][0, 24, 32]) - 2.0) < 1e-4, f"{float(gb['depth'][0, 24, 32]):.5f} (expected 2)")
    d, s = r.shade(gb, light.Light("t", "directional", (0, 0, 0), (0, 0, -1), 2.0, (1, 1, 1), (0, 0, 0), 0.0))
    want = gb["albedo"][:, 24, 32] * 2.0 / math.pi  # vertex albedos differ (colour gradient): compare per channel
    ok &= check(
        "directional light along the view: diffuse = albedo / pi * E",
        float((d[:, 24, 32] - want).abs().max()) < 1e-4,
        f"{d[:, 24, 32].cpu().numpy().round(5).tolist()} vs {want.cpu().numpy().round(5).tolist()}",
    )
    back = make_scene(verts, [[0, 2, 1]], [[0, 0, -1]] * 3, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], 0.5, 1.0)
    gb_b = render.MeshRenderer(back, dev).gbuffer(c2w, K, 64, 64)
    n_hit = int(gb["hit"].sum())
    ok &= check("reversed winding is rasterised too (no back-face culling)", int(gb_b["hit"].sum()) == n_hit and n_hit > 0, f"{n_hit} hit pixels either way")

    # ---- 2/3. unit sphere, coaxial point light at distance 4; the principal point is shifted by half a pixel so
    #      that the centre pixel's ray goes through the pole (normal incidence)
    m = trimesh.creation.icosphere(subdivisions=7)
    verts, faces = m.vertices, np.asarray(m.faces)
    albedo = np.tile(np.array([[0.5, 0.4, 0.3]]), (len(verts), 1))
    rough, spec, inten = 0.3, 0.7, 10.0
    sc = make_scene(verts, faces, verts, albedo, rough, spec)
    r = render.MeshRenderer(sc, dev)
    w = h = 256
    K = camera.intrinsics(w, h, 60, cx=w / 2 + 0.5, cy=h / 2 + 0.5).to(dev)
    c2w = torch.diag(torch.tensor([-1.0, -1.0, 1.0, 1.0], device=dev))
    c2w[2, 3] = -4.0  # camera at (0, 0, -4) looking towards +z (x right, y down)
    gb = r.gbuffer(c2w, K, w, h)
    disc = (math.pi * (h / 2 / math.tan(math.radians(30)) * math.tan(math.asin(0.25))) ** 2) / (h * w)
    ok &= check("sphere from outside: projected disc area", abs(float(gb["hit"].float().mean()) - disc) < 0.002, f"coverage {float(gb['hit'].float().mean()):.4f} vs {disc:.4f}")
    ok &= check("sphere from outside: centre depth = d - r", abs(float(gb["depth"][0, h // 2, w // 2]) - 3.0) < 1e-3, f"{float(gb['depth'][0, h // 2, w // 2]):.5f}")
    lmp = light.Light("L0", "point", (0, 0, -4), (0, 0, 0), inten, (1, 1, 1), (0.2, 0.2, 0.2), 0.0)
    d, s = r.shade(gb, lmp)
    e_irr = inten / 9.0  # the pole is 3 units from the lamp
    want_d = albedo[0] / math.pi * (0.2 + e_irr)
    got_d, got_s = d[:, h // 2, w // 2].cpu().numpy(), float(s[0, h // 2, w // 2])
    err_d = float(np.abs(got_d / want_d - 1).max())
    ok &= check("sphere pole: diffuse vs closed form", err_d < 0.01, f"max rel err {err_d:.5f}")
    # D(1) = 1 / (pi a^2) with a^2 = roughness^4, G = 1, F = F0.  Smooth materials are included on purpose: an epsilon
    # in the denominator of D passes this test at roughness 0.3 and dims the peak by 15x at 0.12, 750x at 0.06.
    for rr in (0.3, 0.12, 0.06):
        if rr == rough:
            s_r = s
        else:  # the roughness is a G-buffer attribute, so the smooth sphere needs its own G-buffer
            r_r = render.MeshRenderer(make_scene(verts, faces, verts, albedo, rr, spec), dev)
            s_r = r_r.shade(r_r.gbuffer(c2w, K, w, h), lmp)[1]
        want_s = spec * (1 / (math.pi * rr**4)) * 1.0 * 0.04 * e_irr / 4
        got = float(s_r[0, h // 2, w // 2])
        ok &= check(f"sphere pole: GGX specular vs closed form, roughness {rr}", abs(got / want_s - 1) < 0.03, f"{got:.5f} vs {want_s:.5f} (rel err {got / want_s - 1:+.4f})")
    want_s = spec * (1 / (math.pi * rough**4)) * 1.0 * 0.04 * e_irr / 4
    peak = torch.nonzero(s.amax(0) == s.amax(0).max())[0]
    near = (peak - torch.tensor([h // 2, w // 2], device=dev)).abs() <= 1
    ok &= check("specular peak at the image centre", bool(near.all()), f"peak at {peak.tolist()[:4]}")
    # the lobe of a smooth material is narrower than a pixel: the dataset's images average the radiance over the pixel
    # footprint (SS x SS samples); check that SS x SS is close to a 15 x 15 reference, and show the centre-only value
    r_s = render.MeshRenderer(make_scene(verts, faces, verts, albedo, 0.05, spec), dev, 0.35)  # the 15 x 15 reference grid needs the room
    fine_s = r_s.gbuffer(c2w, K * render.SS, w * render.SS, h * render.SS)
    ss_a = r_s.footprint(fine_s, *render.shade_set(fine_s, [lmp]), render.SS)[1]
    fine_b = r_s.gbuffer(c2w, K * 15, w * 15, h * 15)
    ss_b = r_s.footprint(fine_b, *render.shade_set(fine_b, [lmp]), 15)[1]
    only = r_s.shade(r_s.gbuffer(c2w, K, w, h), lmp)[1]
    win = (slice(None), slice(h // 2 - 3, h // 2 + 4), slice(w // 2 - 3, w // 2 + 4))
    e_a, e_b, e_o = (float(x[win].sum()) for x in (ss_a, ss_b, only))
    ok &= check(f"pixel-footprint average of a sub-pixel lobe (roughness 0.05): {render.SS} x {render.SS} vs 15 x 15 samples", abs(e_a / e_b - 1) < 0.05,
                f"lobe energy ratio {e_a / e_b:.4f}; shading only the pixel centre gives {e_o / e_b:.3f}")
    hit3 = gb["hit"][None]
    d2, s2 = r.shade(gb, light.Light("L0", "point", (0, 0, -4), (0, 0, 0), 2 * inten, (1, 1, 1), (0.4, 0.4, 0.4), 0.0))
    lin = float(((d2 - 2 * d) / d.clamp(min=1e-6)).abs()[hit3.expand_as(d)].max()) < 1e-4
    lin = lin and float(((s2 - 2 * s).abs() / s.clamp(min=1e-6))[hit3.expand_as(s) & (s > 1e-3)].max()) < 2e-3
    ok &= check("radiance doubles when the light (and its ambient) doubles", lin)
    inside = c2w.clone()
    inside[2, 3] = 0.0  # camera at the centre of the sphere: back faces are the lumen wall
    gb_in = r.gbuffer(inside, K, w, h)
    cov, dep = float(gb_in["hit"].float().mean()), float(gb_in["depth"][0, h // 2, w // 2])
    ok &= check("sphere from inside: every pixel hit, wall at depth r", cov == 1.0 and abs(dep - 1.0) < 1e-3, f"coverage {cov:.3f}, centre depth {dep:.4f}")
    facing = bool(((gb_in["normal"] * gb_in["view"]).sum(0)[gb_in["hit"]] > 0).all()) and bool(((gb["normal"] * gb["view"]).sum(0)[gb["hit"]] > 0).all())
    ok &= check("normals face the camera on both sides", facing)
    d_in, s_in = r.shade(gb_in, light.Light("L0", "point", (0, 0, 0), (0, 0, 0), inten, (1, 1, 1), (0, 0, 0), 0.0))
    ok &= check("light at the centre of the sphere: E = I / r^2 everywhere", float((d_in.amax(0)[gb_in["hit"]] / (0.5 / math.pi * inten) - 1).abs().max()) < 1e-3)
    shot = (d + s).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    io.save_png(Path(__file__).resolve().parent / "_selftest_sphere.png", (shot * 255 + 0.5).astype(np.uint8))

    # ---- 4. trajectory
    basis = (torch.tensor([1.0, 0, 0]), torch.tensor([0, 1.0, 0]), torch.tensor([0, 0, 1.0]))
    poses = camera.trajectory(512, basis, 0.0)
    ds = [p["dist"] for p in poses]
    ok &= check("distance law 2r -> 8r, geometric", abs(ds[0] - 2) < 1e-6 and abs(ds[-1] - 8) < 1e-6 and abs(ds[256] - 4.0) < 0.01, f"d0 {ds[0]:.4f} d256 {ds[256]:.4f} d511 {ds[-1]:.4f}")
    ok &= check("azimuth 0 -> 90 degrees", abs(poses[-1]["theta_deg"] - 90) < 1e-6 and abs(poses[255]["theta_deg"] - 45) < 0.1)
    c = [p["c2w"][:3, 3] for p in poses]
    look = max(abs(float((p["c2w"][:3, 2] * -ci).sum() / ci.norm() - 1)) for p, ci in zip(poses, c))
    ok &= check("camera always looks at the centre", look < 1e-5)
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
