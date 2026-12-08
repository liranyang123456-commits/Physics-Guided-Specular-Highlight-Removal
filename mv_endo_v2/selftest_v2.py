"""Self-test of what v2 adds to the generator (needs no dataset).

5. the polarisation bracket: the analyser factor against Fresnel's formula, zero for the parallel component at
   Brewster's angle, one for both at normal incidence, the two states summing to twice the unpolarised specular,
   and no effect for a coaxial light;
6. the camera paths: every frame of the video path has a neighbour at least 15 degrees away within 60 frames and
   consecutive frames lie below 1 degree; the approach path keeps its direction and closes in;
7. the mesh deformation: the identity at zero amplitudes, unit normals and unit bounding radius otherwise;
8. the bracket lights: intensity ratios, off-axis angles, the polarisation lights on the direction-bracket geometry;
9. the camera with a given exposure: the exposure passes through and the stored image scales with the light.

Run (WSL, after ``source env.sh``):  python -I -u selftest_v2.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvds import camera, light, mesh, render, sensor  # noqa: E402
from generate import light_entry  # noqa: E402
from selftest import check, make_scene  # noqa: E402


def fresnel(cos_i, n):
    """Unpolarised-light Fresnel reflectance components of a dielectric (air outside), the reference implementation."""
    c, g = float(cos_i), math.sqrt(n * n - 1 + float(cos_i) ** 2)
    return ((c - g) / (c + g)) ** 2, ((n * n * c - g) / (n * n * c + g)) ** 2


def main():
    dev = torch.device("cuda")
    ok = True
    # ---- 5. the analyser factor
    n = 1.4
    spec = torch.full((1, 1, 1), ((n - 1) / (n + 1)) ** 2 / 0.04, device=dev)  # the weight that gives F0 of n = 1.4
    worst = 0.0
    for deg in (0, 10, 20, 30, 40, 50, 60, 70, 80):
        c = torch.full((1, 1, 1), math.cos(math.radians(deg)), device=dev)
        r_s, r_p = fresnel(c, n)
        got_s, got_p = float(render.analyser_factor(c, spec, "s")), float(render.analyser_factor(c, spec, "p"))
        worst = max(worst, abs(got_s - 2 * r_s / (r_s + r_p)), abs(got_p - 2 * r_p / (r_s + r_p)))
    ok &= check("analyser factors against Fresnel's formula (n = 1.4, 0-80 degrees)", worst < 2e-4, f"max abs error {worst:.2e}")
    c_b = math.cos(math.atan(n))  # Brewster's angle: the parallel component vanishes
    ok &= check("parallel component zero at Brewster's angle", float(render.analyser_factor(torch.full((1, 1, 1), c_b, device=dev), spec, "p")) < 2e-4)
    ok &= check("both components one at normal incidence", abs(float(render.analyser_factor(torch.ones(1, 1, 1, device=dev), spec, "s")) - 1) < 1e-5
                and abs(float(render.analyser_factor(torch.ones(1, 1, 1, device=dev), spec, "p")) - 1) < 1e-5)
    m = trimesh.creation.icosphere(subdivisions=5)
    albedo = np.tile(np.array([[0.5, 0.4, 0.3]]), (len(m.vertices), 1))
    sc = make_scene(m.vertices, np.asarray(m.faces), m.vertices, albedo, 0.2, 1.0)
    r = render.MeshRenderer(sc, dev)
    w = h = 128
    K = camera.intrinsics(w, h, 60).to(dev)
    c2w = torch.diag(torch.tensor([-1.0, -1.0, 1.0, 1.0], device=dev))
    c2w[2, 3] = -4.0  # camera at (0, 0, -4) looking towards +z
    gb = r.gbuffer(c2w, K, w, h)
    lamp = light.Light("t", "point", (4 * math.sin(math.radians(60)), 0.0, -4 * math.cos(math.radians(60))), (0, 0, 0), 10.0, (1, 1, 1), (0, 0, 0), 0.0)
    hit = gb["hit"]
    rel_on = lambda got, want: float(((got - want).abs() / want.clamp(min=1e-9))[:, hit].max())  # noqa: E731  worst pixel on the sphere
    d_none, s_none = r.shade(gb, lamp)
    d_s, s_s = r.shade(gb, lamp, polar="s")
    d_p, s_p = r.shade(gb, lamp, polar="p")
    ok &= check("a polariser over the lamp leaves the diffuse unchanged, in either orientation", torch.equal(d_s, d_none) and torch.equal(d_p, d_none))
    ok &= check("the two polariser orientations together give twice the unpolarised specular (sphere, light 60 degrees off-axis)", rel_on(s_s + s_p, 2 * s_none) < 1e-4, f"max rel deviation {rel_on(s_s + s_p, 2 * s_none):.2e}")
    share_p = float((s_p.sum() / (s_s + s_p).sum()).cpu())
    ok &= check("at 60 degrees off-axis the crossed orientation keeps well under half of the specular", share_p < 0.4, f"{share_p:.3f} of the analysed specular")
    kept = float((s_p.sum() / s_none.sum()).cpu())
    ok &= check("... about a third of the unpolarised specular in energy", kept < 0.45, f"{kept:.3f} of the unanalysed specular")
    coax = light.Light("t", "point", (0, 0, -4), (0, 0, 0), 10.0, (1, 1, 1), (0, 0, 0), 0.0)
    d_n, s_n = r.shade(gb, coax)
    d_c, s_c = r.shade(gb, coax, polar="p")
    ok &= check("coaxial light: the polariser changes nothing", torch.equal(d_c, d_n) and rel_on(s_c, s_n) < 1e-5, f"max rel deviation of the specular {rel_on(s_c, s_n):.2e}")
    f = r.analyser_map(gb, coax, "p")[0][hit]
    ok &= check("coaxial light: the polariser factor is one wherever the surface is hit", float((f - 1).abs().max()) < 1e-5, f"max deviation {float((f - 1).abs().max()):.2e}")

    # ---- 6. the camera paths
    rng = np.random.default_rng(0)
    replay = 0.0
    for kind, dist in (("video", (2.5, 4.0)), ("approach", (8.0, 2.0)), ("orbit", (2.0, 8.0))):
        poses = camera.path(kind, 512, camera.orbit_basis(rng), 30.0, 90.0, (0.0, 0.0), dist, 5.0, (0, 0, 0), seed=3)
        for k in (1, 200, 511):  # the motion record carries camera k-1 onto camera k
            mo = camera.relative(poses[k - 1], poses[k])
            T = torch.eye(4)
            T[:3, :3], T[:3, 3] = torch.tensor(mo["R"]), torch.tensor(mo["t"])
            replay = max(replay, float((poses[k - 1]["c2w"] @ T - poses[k]["c2w"]).abs().max()))
        origin = torch.zeros(3)
        step = max(camera.angular_distance(poses[k - 1], poses[k], origin) for k in range(1, 512))
        if kind == "video":
            far = [max(camera.angular_distance(poses[k], poses[j], origin) for j in range(max(0, k - 60), min(512, k + 61), 4) if j != k) for k in range(0, 512, 16)]
            ok &= check("video path: every 16th frame has a neighbour at least 15 degrees away within 60 frames", min(far) > 15.0, f"smallest largest change {min(far):.2f} deg")
            ok &= check("video path: consecutive frames lie below 1 degree", step < 1.0, f"largest step {step:.3f} deg")
        elif kind == "approach":
            same = max(abs(p["theta_deg"] - poses[0]["theta_deg"]) for p in poses) + max(abs(p["elev_deg"] - poses[0]["elev_deg"]) for p in poses)
            ok &= check("approach path: the direction is fixed and the distance shrinks 8r -> 2r", same < 1e-6 and abs(poses[0]["dist"] - 8) < 1e-6 and abs(poses[-1]["dist"] - 2) < 1e-6)
        else:
            ok &= check("orbit path: as v1 (90 degrees, 2r -> 8r)", abs(poses[-1]["theta_deg"] - poses[0]["theta_deg"] - 90) < 1e-6 and abs(poses[-1]["dist"] - 8) < 1e-6)
    ok &= check("the motion record replays the trajectory: c2w_k = c2w_(k-1) @ [R | t]", replay < 1e-5, f"max error {replay:.2e}")

    # ---- 7. the mesh deformation
    m = trimesh.creation.icosphere(subdivisions=4)
    v0, f = m.vertices / np.linalg.norm(m.vertices, axis=1).max(), np.asarray(m.faces)
    v_id, n_id = mesh.deform(v0, f, mesh.DeformConfig(1, 0.0, 0.0, 0.0))
    ok &= check("deformation with zero amplitudes keeps the vertices", float(np.abs(v_id - v0).max()) < 1e-6)
    v_d, n_d = mesh.deform(v0, f, mesh.DeformConfig(1, 0.04, 12.0, 0.12))
    moved = float(np.linalg.norm(v_d - v0, axis=1).mean())
    ok &= check("deformation moves the vertices by a few per cent and keeps the normals unit", 0.005 < moved < 0.2 and float(np.abs(np.linalg.norm(n_d, axis=1) - 1).max()) < 1e-4,
                f"mean displacement {moved:.4f} radii, max normal length error {float(np.abs(np.linalg.norm(n_d, axis=1) - 1).max()):.2e}")

    # ---- 8. the bracket lights: the camera at (0, 0, -3) looking along +z at the object centre (the origin), 3 radii away
    c2w = torch.eye(4)
    c2w[2, 3] = -3.0
    pose = dict(c2w=c2w, dist=3.0)
    names = ["L0", "I025", "I400", "D10a", "D10b", "D10c", "D90a", "Q90par", "Q90perp", "L3a"]
    plan = light.plan(light.LightConfig(variants=tuple(names), intensity=2.0), 0, pose, (2.0, 8.0))
    l0 = plan["L0"][0]
    ok &= check("intensity brackets scale the light and its ambient", abs(plan["I025"][0].intensity / l0.intensity - 0.25) < 1e-6 and abs(np.asarray(plan["I025"][0].ambient) / np.asarray(l0.ambient) - 0.25).max() < 1e-6
                and abs(plan["I400"][0].intensity / l0.intensity - 4) < 1e-6)
    centre, eye = np.zeros(3), c2w[:3, 3].numpy()
    off = lambda p: math.degrees(math.acos(float(np.dot(np.asarray(p) / np.linalg.norm(p), eye / np.linalg.norm(eye)))))  # noqa: E731  light vs camera, seen from the centre
    pc = lambda p: (np.asarray(p) - eye).round(6).tolist()  # noqa: E731  in the camera frame (no rotation here)
    ok &= check("direction brackets sit at their off-axis angle as seen from the centre, as far from it as the camera",
                abs(off(plan["D10a"][0].position) - 10) < 1e-3 and abs(off(plan["D10c"][0].position) - 10) < 1e-3 and abs(np.linalg.norm(plan["D10a"][0].position) - 3.0) < 1e-4
                and abs(off(plan["L0"][0].position)) < 1e-4)
    ok &= check("the azimuths a-d run 0, 90, 180, 270 degrees around the camera frame (x right, y down)",
                pc(plan["D10a"][0].position)[0] > 0.5 and abs(pc(plan["D10a"][0].position)[1]) < 1e-6 and pc(plan["D10b"][0].position)[1] > 0.5
                and pc(plan["D10c"][0].position)[0] < -0.5 and pc(plan["D90a"][0].position)[0] > 2.9)
    ok &= check("polarisation brackets use the direction-bracket geometry at azimuth 0", np.allclose(plan["Q90par"][0].position, plan["Q90perp"][0].position)
                and np.allclose(plan["Q90par"][0].position, plan["D90a"][0].position) and abs(off(plan["Q90par"][0].position) - 90) < 1e-6)
    ok &= check("the polarised lamp is the unpolarised bracket's lamp itself: same intensity, ambient and radius",
                plan["Q90par"][0].intensity == plan["D90a"][0].intensity and np.allclose(plan["Q90perp"][0].ambient, plan["D90a"][0].ambient)
                and plan["Q90perp"][0].intensity == plan["Q90par"][0].intensity and plan["Q90perp"][0].radius == plan["D90a"][0].radius)
    ok &= check("families and exposure factors", [light.family(x) for x in names] == ["base", "intensity", "intensity", "direction", "direction", "direction", "direction", "polar", "polar", "ambient"]
                and [light.exposure_factor(x) for x in names] == [1] * 10 and light.polar_state("Q60perp") == "p" and light.polar_state("L0") is None)
    ok &= check("nominal bracket angles", [light.bracket_angle(x) for x in ("D30a", "Q60perp", "L0", "I200")] == [30.0, 60.0, None, None])

    # the recorded angles: the video path's look-at target drifts, so a bracket lamp is at its nominal angle seen from the
    # object centre (the angle it is placed by) and a degree or two off seen from the target
    ent0 = {name: light_entry(plan[name][0], c2w.numpy(), np.zeros(3)) for name in ("L0", "D10a", "Q90perp")}
    ok &= check("looking at the object centre the two recorded angles agree: the lamps at their nominal angle, the coaxial light on the axis",
                all(abs(ent0[name]["offaxis_deg"] - (light.bracket_angle(name) or 0.0)) < 1e-4 and abs(ent0[name]["offaxis_centre_deg"] - ent0[name]["offaxis_deg"]) < 1e-4 for name in ent0),
                " ".join(f"{name} {ent0[name]['offaxis_deg']:.3f} / {ent0[name]['offaxis_centre_deg']:.3f}" for name in ent0))
    vid = camera.path("video", 512, camera.orbit_basis(rng), 30.0, 90.0, (0.0, 0.0), (2.5, 4.0), 5.0, (0, 0, 0), seed=3)
    err_c, dev_t, coax_off = 0.0, 0.0, 0.0
    for p in vid[::16]:
        pl = light.plan(light.LightConfig(variants=("L0", "D30a", "Q30perp")), 0, p, (2.5, 4.0))
        ent = {name: light_entry(pl[name][0], p["c2w"].numpy(), np.asarray(p["target"])) for name in pl}
        err_c = max(err_c, max(abs(ent[name]["offaxis_centre_deg"] - 30) for name in ("D30a", "Q30perp")), abs(ent["L0"]["offaxis_deg"]))
        dev_t = max(dev_t, abs(ent["D30a"]["offaxis_deg"] - 30))
        coax_off = max(coax_off, ent["L0"]["offaxis_centre_deg"])
    ok &= check("video path: the bracket lamps stay at their nominal angle seen from the object centre, while seen from the drifted target they are 1-3 degrees off",
                err_c < 1e-4 and 1.0 < dev_t < 3.0 and 0.2 < coax_off < 3.0,
                f"largest error seen from the centre {err_c:.1e} deg; seen from the target: D30a up to {dev_t:.2f} deg off, the coaxial light up to {coax_off:.2f} deg off the viewing axis")

    # ---- 9. the camera with a given exposure
    cam = sensor.Sensor(sensor.SensorConfig(shot_noise=0.0, read_noise=0.0), (1, 1, 1), 0, dev)
    x = torch.rand(3, 64, 64, device=dev) * 0.3 + 0.05
    valid = torch.ones(64, 64, dtype=torch.bool, device=dev)
    rgb, gt, mask, s = cam.expose(x, x, valid, exposure=0.5)
    lin = torch.from_numpy(np.asarray(rgb)).to(dev).permute(2, 0, 1).float() / 255
    lin = torch.where(lin <= 0.04045, lin / 12.92, ((lin + 0.055) / 1.055) ** 2.4)
    vig = cam.vignette(64, 64, dev)[0]
    want = x * 0.5 * cam.gain.view(3, 1, 1) * vig
    rel = float(((lin - want).abs() / (want + 4e-4)).max())  # 4e-4: about one 8-bit step of the dark end of the transfer
    ok &= check("a given exposure is used as it is (image = srgb(x * gain * exposure * vignette) to 8-bit accuracy)", s == 0.5 and rel < 0.03, f"exposure {s}, max rel deviation {rel:.4f}")
    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
