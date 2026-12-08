"""G5: cross-check of the analytic rasteriser against Mitsuba 3 path tracing (CPU, LLVM backend).

Mitsuba is used as an independent reference for geometry, visibility and light transport:

1. diffuse:  Mitsuba 'diffuse' BSDF + point light vs. the analytic diffuse lobe (no ambient).  This is an exact
             comparison up to sampling / interpolation differences.
2. specular: Mitsuba 'roughdielectric' (GGX, IOR chosen to give the same normal-incidence reflectance) vs. the
             analytic Cook-Torrance term.  The project's model uses Schlick-GGX visibility and Schlick Fresnel,
             Mitsuba exact Smith / Fresnel, so only the lobe shape, peak and area are compared (a documented
             approximation, not an identity).

The specular lobe is checked at roughness 0.3, 0.12 and 0.06 (smooth materials matter: their highlights are the
ones an epsilon in the GGX denominator would dim).  Both are run on a unit sphere (closed-form geometry) and the
diffuse one on frame 0 of a generated sequence.

Run (WSL, after ``source env.sh``):  python -I -u mitsuba_check.py [<sequence dir>]
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import mitsuba as mi

mi.set_variant("llvm_ad_rgb")  # the only CPU RGB variant in Mitsuba 3.9
import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mvds import camera, light, render  # noqa: E402
from mvds.reader import Sequence  # noqa: E402
from selftest import make_scene  # noqa: E402

W = H = 384
DIST, INTEN = 4.0, 10.0
ALBEDO = (0.5, 0.4, 0.3)
ROUGH, SPEC = 0.3, 0.7


def sensor_dict(c2w, w, h, fov):
    """Perspective sensor with the dataset's camera axes (x right, y down, z forward); FOV along x.

    Mitsuba 3.9 camera frame (verified with markers): local +z is the view direction, local +y is image up, local +x
    is image *left*.  So the columns are (-x_cam, -y_cam, z_cam).
    """
    c2w = np.asarray(c2w)
    left, up, fwd = -c2w[:3, 0], -c2w[:3, 1], c2w[:3, 2]
    o = c2w[:3, 3]
    m = [[left[0], up[0], fwd[0], o[0]], [left[1], up[1], fwd[1], o[1]], [left[2], up[2], fwd[2], o[2]], [0, 0, 0, 1]]
    return {"type": "perspective", "to_world": mi.ScalarTransform4f(m), "fov": fov, "fov_axis": "x", "film": {"type": "hdrfilm"}}


def mitsuba_image(objects, c2w, light_pos, intensity, fov, spp=64, size=None, setup=None, color=None):
    """Direct-only path-traced image (max_depth 2: surface -> light) as (3, h, w) float64."""
    w, h = size or (W, H)
    scene = mi.load_dict(
        {
            "type": "scene",
            "light": {"type": "point", "position": [float(x) for x in light_pos], "intensity": light_spectrum(intensity, color)},
            "sensor": sensor_dict(c2w, w, h, fov),
            "integrator": {"type": "path", "max_depth": 2},
            **objects,
        }
    )
    # the film size is not accepted through the dict parser in 3.9; it must go through the sensor so that the
    # projection's aspect ratio is recomputed (setting only the film leaves the default 4:3 projection)
    sensor = mi.traverse(scene.sensors()[0])
    sensor["film.size"] = mi.ScalarVector2u(w, h)
    sensor.update()
    if setup is not None:
        setup(mi.traverse(scene))
    img = mi.render(scene, spp=spp)
    return np.array(img)[..., :3].transpose(2, 0, 1).astype(np.float64)


def light_spectrum(intensity, color=None):
    """Point-light intensity as a spectrum: white, or the given linear RGB colour times the intensity."""
    if color is None:
        return {"type": "uniform", "value": float(intensity)}
    return {"type": "rgb", "value": mi.ScalarColor3f(*(np.asarray(color, dtype=np.float64) * intensity))}


def psnr(a, b, mask):
    err = ((a - b) ** 2).sum(0)[mask].mean()
    return 10 * math.log10(max(float(a.max()) ** 2, 1e-30) / max(float(err), 1e-30))


def lobe(img):
    lum = img.max(0)
    region = lum > 0.05 * lum.max()
    ys, xs = np.nonzero(region)
    return dict(peak=float(lum.max()), area=int(region.sum()), centroid=(float(ys.mean()), float(xs.mean())), region=region)


def main():
    dev = torch.device("cuda")
    ok = True
    # ---------------- unit sphere ----------------
    m = trimesh.creation.icosphere(subdivisions=6)
    verts, faces = m.vertices, np.asarray(m.faces)
    albedo = np.tile(np.array([ALBEDO]), (len(verts), 1))
    c2w = np.diag([-1.0, -1.0, 1.0, 1.0])
    c2w[2, 3] = -DIST
    fov = 60.0
    K = camera.intrinsics(W, H, fov)
    r = render.MeshRenderer(make_scene(verts, faces, verts, albedo, ROUGH, SPEC), dev)
    gb = r.gbuffer(torch.tensor(c2w, dtype=torch.float32, device=dev), K.to(dev), W, H)
    lmp = light.Light("L0", "point", (0, 0, -DIST), (0, 0, 0), INTEN, (1, 1, 1), (0, 0, 0), 0.0)
    mine_d, mine_s = r.shade(gb, lmp)
    mine_d, mine_s = mine_d.cpu().numpy().astype(np.float64), mine_s.cpu().numpy().astype(np.float64)
    obj = gb["hit"].cpu().numpy()
    f0 = 0.04 * SPEC
    eta = (1 + math.sqrt(f0)) / (1 - math.sqrt(f0))
    common = {"type": "sphere", "radius": 1.0}

    def set_ior(params):
        params["obj.bsdf.eta"] = mi.Float(eta)  # not accepted through the dict parser in 3.9
        params.update()

    ref_d = mitsuba_image({"obj": {**common, "bsdf": {"type": "diffuse", "reflectance": mi.ScalarColor3f(*ALBEDO)}}}, c2w, (0, 0, -DIST), INTEN, fov)
    ref_obj = ref_d.max(0) > 0
    print(f"[sphere] silhouette: analytic {int(obj.sum())} px, Mitsuba {int(ref_obj.sum())} px, differing pixels {int((obj ^ ref_obj).sum())}")
    p_d = psnr(mine_d, ref_d, obj & ref_obj)
    print(f"[sphere] diffuse  : PSNR {p_d:.1f} dB over the object (exact comparison)")
    ok &= p_d > 50.0
    # Specular at three roughness values, each pixel the mean over the pixel footprint on both sides (Mitsuba averages
    # jittered samples, the rasteriser its SS x SS grid), so the peaks and the energies are directly comparable.
    c2w_t, K_dev = torch.tensor(c2w, dtype=torch.float32, device=dev), K.to(dev)
    for rr, spp in ((0.3, 256), (0.12, 2048), (0.05, 16384)):
        r_r = r if rr == ROUGH else render.MeshRenderer(make_scene(verts, faces, verts, albedo, rr, SPEC), dev)
        mine_s = r_r.shade_full(r_r.gbuffer(c2w_t, K_dev * render.SS, W * render.SS, H * render.SS), [lmp])[1].cpu().numpy().astype(np.float64)
        centre_s = r_r.shade(r_r.gbuffer(c2w_t, K_dev, W, H), lmp)[1].cpu().numpy().astype(np.float64)
        ref_s = mitsuba_image({"obj": {**common, "bsdf": {"type": "roughdielectric", "alpha": rr**2}}}, c2w, (0, 0, -DIST), INTEN, fov, spp=spp, setup=set_ior)
        mine_l, ref_l = lobe(mine_s), lobe(ref_s)
        win = np.zeros((H, W), bool)
        win[H // 2 - 12 : H // 2 + 13, W // 2 - 12 : W // 2 + 13] = True
        e_mine, e_ref, e_centre = float(mine_s[:, win].sum()), float(ref_s[:, win].sum()), float(centre_s[:, win].sum())
        ratio_energy, ratio_peak, ratio_area = e_mine / e_ref, mine_l["peak"] / ref_l["peak"], mine_l["area"] / ref_l["area"]
        print(f"[sphere] specular, roughness {rr}: peak analytic {mine_l['peak']:.4f} vs Mitsuba {ref_l['peak']:.4f} (ratio {ratio_peak:.3f}); energy in the centre window "
              f"{e_mine:.2f} vs {e_ref:.2f} (ratio {ratio_energy:.3f}); lobe area {mine_l['area']} vs {ref_l['area']} px (ratio {ratio_area:.3f}); centroid "
              f"{tuple(round(x, 2) for x in mine_l['centroid'])} vs {tuple(round(x, 2) for x in ref_l['centroid'])}")
        print(f"[sphere]            for reference, shading only the pixel centre: peak {float(centre_s.max()):.4f}, energy {e_centre:.2f}")
        ok &= 0.8 < ratio_energy < 1.25 and 0.75 < ratio_peak < 1.4 and (rr != 0.3 or 0.7 < ratio_area < 1.4)

    # ---------------- dataset frame ----------------
    if len(sys.argv) > 1:
        seq = Sequence(sys.argv[1])
        k = 0
        mesh = seq.mesh()
        w, h = seq.res
        r = render.MeshRenderer(seq.scene(), dev)
        gb = r.gbuffer(seq.c2w(k).to(dev), torch.tensor(seq.K, dtype=torch.float32, device=dev), w, h)
        l0 = seq.light(k, "L0")[0]
        lmp = light.Light(**{**l0, "ambient": (0, 0, 0)})
        mine_d, _ = r.shade(gb, lmp)
        mine_d = mine_d.cpu().numpy().astype(np.float64)
        obj = gb["hit"].cpu().numpy()
        mm = mi.Mesh("colon", vertex_count=len(mesh["verts"]), face_count=len(mesh["faces"]), has_vertex_normals=True)
        p = mi.traverse(mm)
        p["vertex_positions"] = mi.TensorXf(mesh["verts"].astype(np.float32).ravel())
        p["vertex_normals"] = mi.TensorXf(mesh["normals"].astype(np.float32).ravel())
        p["faces"] = mi.TensorXu(mesh["faces"].astype(np.uint32).ravel())
        p.update()
        mm.add_attribute("vertex_color", 3, mi.Float(np.clip(mesh["albedo"].astype(np.float32), 1e-4, 1.0).ravel()))  # per-vertex float attribute
        mm.set_bsdf(mi.load_dict({"type": "diffuse", "reflectance": {"type": "mesh_attribute", "name": "vertex_color"}}))
        ref = mitsuba_image({"colon": mm}, seq.poses[k]["c2w"], lmp.position, lmp.intensity, seq.meta["camera"]["fov_deg"], spp=64, size=(w, h), color=lmp.color)
        ref_obj = ref.max(0) > 0
        both = obj & ref_obj
        p = psnr(mine_d, ref, both)
        # Mitsuba averages jittered samples over each pixel, the rasteriser samples the pixel centre: fine geometric
        # detail differs pixel by pixel.  The criterion is therefore on the low-passed images (8 x 8 box filter).
        def box(x):
            return x.reshape(x.shape[0], h // 8, 8, w // 8, 8).mean((2, 4)) if x.ndim == 3 else x.reshape(h // 8, 8, w // 8, 8).mean((1, 3))

        full = box(both.astype(np.float64)) > 0.999
        p8 = psnr(box(mine_d), box(ref), full)
        mean_ratio = float(ref[:, both].mean() / mine_d[:, both].mean())
        print(f"[{seq.root.name} frame 0] silhouette: analytic {int(obj.sum())} px, Mitsuba {int(ref_obj.sum())} px, differing pixels {int((obj ^ ref_obj).sum())}")
        print(f"[{seq.root.name} frame 0] diffuse (L0, ambient off): PSNR {p:.1f} dB at full resolution, {p8:.1f} dB low-passed (8 x 8); "
              f"mean Mitsuba / analytic {mean_ratio:.4f}")
        ok &= p8 > 45.0 and abs(mean_ratio - 1.0) < 0.01
    print("CROSS-CHECK PASS" if ok else "CROSS-CHECK OUTSIDE TOLERANCE")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
