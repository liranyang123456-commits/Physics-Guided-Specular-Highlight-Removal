"""Generate one sequence: mesh scene -> camera path -> per-frame G-buffer, light variants and camera images.

Layout of one sequence directory:

    scene.json    geometry / materials / path / light / sensor settings, units and conventions
    mesh.npz      verts (V,3) normals (V,3) faces (F,3) face_id (F,) albedo (V,3) roughness specular metalness (V,1) region (V,)
    poses.json    K and, per frame, c2w (4x4 camera-to-world, OpenCV axes), theta, elevation, distance, target
    lights.json   per frame and variant: the light list (position / direction / intensity / colour / ambient / radius);
                   with L5: l5_targets, per frame, the flattened pixel index each flash aims at (the fill light has none)
    frames.json   per frame and variant: the camera exposure; the white-balance gain per variant; frames_of: the frames
                   at which each variant exists; the exposure rule of each variant
    gbuf/%06d.nds        albedo f16 (3,H,W) normal i16 (3,H,W) depth f32 (1,H,W) mat f16 (3,H,W: roughness, specular, metalness) id u8
                         albedo and mat: means over the pixel footprint, as the images; normal, depth, id: the centre samples
    hdr/<variant>/%06d.nds      linear radiance, f16 (3,H,W), unclipped;  specular = hdr - diffuse
    diffuse/<variant>/%06d.nds  diffuse lobe only, f16
    rgb/<variant>/%06d.png      simulated camera image (sRGB, 8 bit)
    gt/<variant>/%06d.png       the same camera applied to the diffuse lobe only
    mask/<variant>/%06d.png     255 where the specular part exceeds the sensor's mask threshold
    polar/<P variant>/%06d.nds  v2: the analyser factor of the specular at the pixel centres, f16 (1,H,W)
    light_pose.json      v2: per frame, every light in the camera frame - position, direction, the off-axis angle as seen
                         from the target and the one as seen from the object centre (the brackets' nominal angle),
                         attenuation and normal irradiance at the target - and the camera motion since the previous
                         frame (its pose in the previous camera frame) and the change of viewpoint
    preview.png, preview_brackets.png

Base light variants are rendered at every frame and each has its own simulated camera (own auto-exposure loop, gain
and noise).  The brackets of v2 (light direction, intensity, polarisation, ambient) exist at the station frames only
and are taken by the L0 camera of that frame: its gain and its exposure, so that the frames of a station differ by the
light alone (the polarisation brackets are the lamp of the direction bracket of the same angle behind a polariser: same
diffuse, same exposure); their noise is drawn separately, as so many takes.  The camera sees exactly the float16
buffers that are stored, so rgb is reproducible from the files (verify.py checks this).

Run (WSL, after ``source env.sh``):
    python -I -u generate.py --scene cecum --out <dir> --frames 512 --res 512 --variants L0,L2r,L5 --brackets direction,intensity,polar,ambient
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvds import camera, io, light, material, mesh, render, scene as scene_mod, sensor, target  # noqa: E402
from mvds import __version__  # noqa: E402

DIST = {"orbit": (2.0, 8.0), "video": (2.5, 4.0), "approach": (8.0, 2.0)}  # default distance range per path, in model radii
CACHE = "/root/zc_cache/mvds2_meshes"


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True)
    p.add_argument("--scene", default="cecum", help="cecum | descending | sigmoid | transverse | sigmoid2 | rectum | cecum2 | tube")
    p.add_argument("--seed", type=int, default=0, help="mesh rotation + materials (+ deformation, when asked for)")
    p.add_argument("--orbit-seed", type=int, default=None, help="orbit plane, start azimuth, roll, light colour, path phases (default: --seed)")
    p.add_argument("--path", choices=camera.PATHS, default="orbit", help="camera path (v2)")
    p.add_argument("--frames", type=int, default=512)
    p.add_argument("--res", type=int, default=512)
    p.add_argument("--fov", type=float, default=60.0)
    p.add_argument("--variants", default="L0,L1,L2r", help="base light variants: rendered at every frame")
    p.add_argument("--brackets", default="", help="v2 bracket families rendered at the station frames: direction,intensity,polar,ambient (needs L0)")
    p.add_argument("--bracket-every", type=int, default=8, help="a bracket frame every so many frames (the ambient brackets every --ambient-every)")
    p.add_argument("--ambient-every", type=int, default=16)
    p.add_argument("--bracket-angles", default="10,30", help="direction brackets: off-axis angles in degrees, at four azimuths each")
    p.add_argument("--bracket-intensities", default="0.25,0.5,2,4", help="intensity brackets: multiples of the light intensity")
    p.add_argument("--polar-angles", default="30,60,90", help="polarisation brackets: off-axis angles of the light in degrees, each behind two analysers")
    p.add_argument("--sweep", type=float, nargs=2, default=[0.0, 90.0], help="orbit: azimuth range in degrees")
    p.add_argument("--dist", type=float, nargs=2, default=None, help="camera distance range in model radii (default: 2-8 orbit, 2.5-4 video, 8-2 approach)")
    p.add_argument("--elev", type=float, nargs=2, default=[0.0, 0.0])
    p.add_argument("--sway", type=float, default=15.0, help="video: azimuth swing, degrees")
    p.add_argument("--period", type=float, default=120.0, help="video: frames per azimuth swing")
    p.add_argument("--drift", type=float, default=0.06, help="video: drift of the look-at point, in model radii")
    p.add_argument("--ambient", type=float, default=0.2)
    p.add_argument("--tilt", type=float, default=30.0)
    p.add_argument("--light-radius", type=float, default=0.015, help="source radius in model radii (0 = point source)")
    p.add_argument("--wet", type=float, default=0.3)
    p.add_argument("--fluid", type=float, default=0.05)
    p.add_argument("--ior", type=float, default=1.4)
    p.add_argument("--vessels", type=float, default=0.45)
    p.add_argument("--deform", type=float, default=0.0, help="v2: strength of the mesh deformation along the normals, in model radii (0 = off)")
    p.add_argument("--bend", type=float, default=12.0, help="v2: bend of the deformed mesh, degrees")
    p.add_argument("--bloom", type=float, default=0.0, help="v2: veiling glare, share of the over-range signal that is scattered (0 = off)")
    p.add_argument("--no-diffuse", action="store_true", help="do not store the diffuse lobe (it can be re-rendered)")
    p.add_argument("--dry", action="store_true", help="metadata only (scene / mesh / poses / lights / exposures), no images")
    p.add_argument("--targets", type=int, default=32, help="L5: targeted lights per frame, at most")
    p.add_argument("--target-radius", type=float, default=0.004, help="L5: source radius in model radii")
    p.add_argument("--target-incidence", type=float, default=45.0, help="L5: targeting limited to patches seen within this angle of normal incidence")
    p.add_argument("--target-ratio", type=float, default=0.35, help="L5: specular aimed for at each target, relative to the diffuse radiance there")
    p.add_argument("--target-max-intensity", type=float, default=1.0, help="L5: brightest flash, in units of the main light")
    p.add_argument("--target-separation", type=float, default=0.0, help="L5: no two targets of a frame closer than this in the image (pixels)")
    p.add_argument("--target-pool", type=int, default=16, help="L5: candidates considered per flash")
    p.add_argument("--mem-fraction", type=float, default=0.2)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def bracket_names(a):
    """The bracket variants asked for, with their family."""
    fams = [f for f in a.brackets.split(",") if f]
    unknown = [f for f in fams if f not in light.BRACKET_FAMILIES]
    if unknown:
        sys.exit(f"unknown bracket family {unknown}; choose from {light.BRACKET_FAMILIES}")
    out = []
    if "direction" in fams:
        out += [(f"D{int(round(b))}{c}", "direction") for b in map(float, a.bracket_angles.split(",")) for c in "abcd"]
    if "intensity" in fams:
        out += [(f"I{int(round(100 * f)):03d}", "intensity") for f in map(float, a.bracket_intensities.split(","))]
    if "polar" in fams:
        out += [(f"Q{int(round(b))}{s}", "polar") for b in map(float, a.polar_angles.split(",")) for s in ("par", "perp")]
    if "ambient" in fams:
        out += [("L3a", "ambient"), ("L3b", "ambient")]
    return out


def at_station(k, fam, every, ambient_every):
    """Is a variant of family `fam` rendered at frame k?"""
    if fam == "base":
        return True
    return k % (ambient_every if fam == "ambient" else every) == 0


def light_entry(l, c2w, tgt):
    """One light of one frame for light_pose.json: world quantities from lights.json, plus the camera frame."""
    l = l if isinstance(l, dict) else l.to_json()
    r, c = c2w[:3, :3], c2w[:3, 3]
    pos = np.asarray(l["position"], dtype=np.float64)
    from_centre = pos if l["kind"] == "point" else np.asarray(l["direction"], dtype=np.float64)
    to_light = from_centre - tgt if l["kind"] == "point" else from_centre
    dist = float(np.linalg.norm(pos - tgt)) if l["kind"] == "point" else None
    view = c - tgt  # from the target towards the camera: a coaxial light is at 0 degrees
    off = math.degrees(math.acos(float(np.clip(np.dot(to_light / max(np.linalg.norm(to_light), 1e-12), view / np.linalg.norm(view)), -1, 1))))
    att = 1 / max(dist**2, 1e-4) if l["kind"] == "point" else 1.0
    return dict(
        position_cam=(r.T @ (pos - c)).tolist(), direction_at_target=(to_light / max(np.linalg.norm(to_light), 1e-12)).tolist(),
        offaxis_deg=off, offaxis_centre_deg=light.offaxis_from_centre(r.T @ from_centre), distance_to_target=dist, attenuation=att,
        irradiance_normal=(np.asarray(l["ambient"]) + np.asarray(l["color"]) * l["intensity"] * att).tolist(),  # on a surface facing the light
        intensity=l["intensity"], color=l["color"], ambient=l["ambient"], radius=l["radius"],
    )


def main():
    a = parse()
    out = Path(a.out)
    if (out / "scene.json").exists() and not a.overwrite:
        sys.exit(f"{out} already holds a sequence (use --overwrite)")
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    deform = None if a.deform <= 0 else mesh.DeformConfig(a.seed + 1000, a.deform, a.bend, 0.12)
    mat_cfg = material.MaterialConfig(
        seed=a.seed, wet_fraction=a.wet, fluid_fraction=a.fluid, ior_tissue=a.ior, vessel_strength=a.vessels
    )
    sc = scene_mod.build(a.scene, a.seed, dev, mat_cfg, cache_dir=CACHE, deform=deform)
    scene_mod.save_mesh(out / "mesh.npz", sc)
    dist = tuple(a.dist) if a.dist is not None else DIST[a.path]
    r = render.MeshRenderer(sc, dev, a.mem_fraction)
    h = w = a.res
    K = camera.intrinsics(w, h, a.fov)
    orng = rng if a.orbit_seed is None else np.random.default_rng(a.orbit_seed)
    basis = camera.orbit_basis(orng)
    start, roll = float(orng.uniform(0, 360)), float(orng.uniform(-10, 10))
    poses = camera.path(a.path, a.frames, basis, start, a.sweep[1] - a.sweep[0], tuple(a.elev), dist, roll, (0.0, 0.0, 0.0),
                        sway_deg=a.sway, period=a.period, drift=a.drift, seed=0 if a.orbit_seed is None else a.orbit_seed)
    base = [v for v in a.variants.split(",") if v]
    if "L0" in base:
        base.remove("L0")
    base = (["L0"] if "L0" in a.variants.split(",") else []) + base
    brackets = bracket_names(a)
    if brackets and (not base or base[0] != "L0"):
        sys.exit("brackets are taken by the L0 camera: put L0 first in --variants")
    families = {v: "base" for v in base} | dict(brackets)
    variants = [v for v in families]
    lcfg = light.LightConfig(
        variants=tuple(base), ambient=a.ambient, tilt_deg=a.tilt, temperature=float(orng.uniform(4500, 6500)), radius=a.light_radius
    )
    world_dirs = None
    if "L4" in base:
        world_dirs = orng.standard_normal((lcfg.world_lights, 3))
        world_dirs = world_dirs / np.linalg.norm(world_dirs, axis=1, keepdims=True)

    # light calibration: with unit intensity, the 99th percentile of the L0 diffuse image of the closest frame is 0.8
    K_dev = K.to(dev)
    k_cal = int(np.argmin([p["dist"] for p in poses]))
    l0 = light.plan(light.LightConfig(variants=("L0",), ambient=a.ambient), 0, poses[k_cal], dist)["L0"][0]
    gb0, fine0 = r.frame(poses[k_cal]["c2w"].to(dev), K_dev, w, h)
    diff0 = r.shade_image(fine0, gb0, [l0])[0]
    lcfg.intensity = float(0.8 / torch.quantile(diff0.permute(1, 2, 0).amax(-1)[diff0.amax(0) > 0], 0.99))
    del gb0, fine0, diff0
    color = light.blackbody(lcfg.temperature)
    scfg = sensor.SensorConfig(bloom=a.bloom)
    seeds = {name: 1000 * a.seed + i for i, name in enumerate(base)}  # one auto-exposure camera per base variant
    seeds.update({name: 1000 * a.seed + len(base) + j for j, (name, _) in enumerate(brackets)})  # ... and its own noise for every bracket
    sensors = {name: sensor.Sensor(scfg, color, seeds[name], dev) for name in base}
    for name, _ in brackets:  # the brackets: the L0 camera's white balance (the same gain), a noise of their own, as separate takes
        sensors[name] = sensor.Sensor(scfg, color, seeds[name], dev)
        sensors[name].gain = sensors["L0"].gain
    tgt_cfg = target.TargetConfig(per_frame=a.targets, radius=a.target_radius, max_incidence_deg=a.target_incidence, ratio=a.target_ratio, max_intensity=a.target_max_intensity,
                                  pool=a.target_pool, separation=a.target_separation)
    planner = target.TargetedLights(sc, tgt_cfg, dev) if "L5" in base else None  # stateful: needs the frames in order
    all_cfg = light.LightConfig(
        variants=tuple(base + [name for name, _ in brackets]), ambient=a.ambient, tilt_deg=a.tilt, temperature=lcfg.temperature, radius=a.light_radius, intensity=lcfg.intensity
    )

    meta = dict(
        format_version=__version__,
        scene=sc.meta,
        material=asdict(mat_cfg),
        trajectory=dict(
            path=a.path, frames=a.frames, sweep_deg=list(a.sweep), start_azimuth_deg=start, elevation_deg=list(a.elev), roll_deg=roll,
            orbit_seed=a.seed if a.orbit_seed is None else a.orbit_seed, material_seed=a.seed,
            distance=list(dist), law="d(t) = d0 * (d1 / d0)^t, t = k / (frames - 1), geometric (log-linear)",
            orbit_basis=[b.tolist() for b in basis], look_at=[0.0, 0.0, 0.0],
            sway_deg=a.sway if a.path == "video" else None, period=a.period if a.path == "video" else None, drift=a.drift if a.path == "video" else None,
        ),
        camera=dict(
            width=w, height=h, fov_deg=a.fov, K=K.tolist(), model="pinhole",
            axes="OpenCV: x right, y down, z forward; c2w is camera-to-world; pixel (i, j) centre at (j + 0.5, i + 0.5)",
        ),
        light=dict(
            asdict(all_cfg), world_dirs=None if world_dirs is None else world_dirs.tolist(), colour=color.tolist(),
            units="radiance is linear and unclipped; the L0 family and the direction brackets scale as 1 / distance^2, L1 and L4 do not; "
            "'direction' points from the surface towards the light; the ambient irradiance of a frame is carried by its first light",
            specular_model="Cook-Torrance GGX, alpha^2 = roughness^4 + (radius / distance)^2, roughness floor %g; the normal "
            "distribution has no epsilon, so the peak of smooth materials is D(1) = 1 / (pi alpha^2)" % render.MIN_ROUGHNESS,
        ),
        brackets=dict(
            families=[f for f in a.brackets.split(",") if f], every=a.bracket_every, ambient_every=a.ambient_every,
            direction_angles=[float(x) for x in a.bracket_angles.split(",")], intensity_factors=[float(x) for x in a.bracket_intensities.split(",")],
            polar_angles=[float(x) for x in a.polar_angles.split(",")],
            camera="the L0 camera of the station frame: its gain and its exposure",
            variants={name: fam for name, fam in brackets},
        ),
        shading=dict(
            samples_per_pixel_axis=render.SS,
            pixel="diffuse and specular are taken at the pixel centre, except where render.footprint_pixels marks the pixel "
            "(a significant specular lobe under-resolved by the pixel, a crease, a silhouette, and one pixel around them): "
            "there a pixel is the mean radiance over the ss x ss samples of its footprint that hit the surface, since a "
            "smooth material's lobe is narrower than a pixel and would alias if only the centre were shaded; gbuf: albedo "
            "and mat are footprint means everywhere, normal, depth and id are the centre samples",
            polarisation="a linear polariser over the lamp passes one Fresnel component of the specular reflection of unpolarised "
            "light (mvds.render.analyser_factor) of off-axis light; the diffuse reflection does not keep the polarisation; the "
            "polarisation brackets are the lamp of the unpolarised bracket of the same angle behind the polariser, so their "
            "diffuse lobe and exposure are that bracket's and hdr(Q<b>par) + hdr(Q<b>perp) = 2 hdr(D<b>a)",
        ),
        sensor=asdict(scfg),
        target=asdict(tgt_cfg) if planner is not None else None,
        variants=variants,
        stores_diffuse=not a.no_diffuse,
        torch=torch.__version__,
        renderer="nvdiffrast rasterisation + analytic shading (mvds/render.py)",
    )
    io.save_json(out / "scene.json", meta)
    io.save_json(
        out / "poses.json",
        dict(K=K.tolist(), frames=[dict(c2w=p["c2w"].tolist(), theta_deg=p["theta_deg"], elev_deg=p["elev_deg"], dist=p["dist"], target=p["target"]) for p in poses]),
    )

    pool = ThreadPoolExecutor(max_workers=6)
    pending = deque()

    def submit(fn, *args):
        pending.append(pool.submit(fn, *args))
        while len(pending) > 32:
            pending.popleft().result()

    lights_all, frames_all, targets_all, poses_all, frames_of = [], [], [], [], {v: [] for v in variants}
    picks = sorted(set(np.linspace(0, a.frames - 1, min(a.frames, 6)).round().astype(int).tolist()))
    for k, pose in enumerate(poses):
        gb, gb_fine = r.frame(pose["c2w"].to(dev), K_dev, w, h)
        hit = gb["hit"]
        if not a.dry:
            nrm = torch.where(hit[None], gb["normal"], torch.zeros_like(gb["normal"]))
            alb_px, mat_px = r.footprint(gb_fine, gb_fine["albedo"], torch.cat([gb_fine["roughness"], gb_fine["specular"], gb_fine["metalness"]]))
            submit(
                io.save,
                out / f"gbuf/{k:06d}.nds",
                dict(
                    albedo=alb_px.half().cpu().numpy(),  # footprint means, like the images: the material the pixel integrates
                    normal=(nrm * 32767).round().to(torch.int16).cpu().numpy(),  # the centre samples: a surface point, for geometry
                    depth=torch.where(hit[None], gb["depth"], torch.zeros_like(gb["depth"])).cpu().numpy(),
                    mat=mat_px.half().cpu().numpy(),
                    id=gb["object_id"].to(torch.uint8)[None].cpu().numpy(),
                ),
            )
        plans = light.plan(all_cfg, k, pose, dist, world_dirs)
        if planner is not None:  # the flashes are kept below what the L5 camera's exposure of this frame leaves free
            plans["L5"] = planner.plan(gb, gb_fine, pose, lcfg, sensors["L5"], credit=[l for ls in plans.values() for l in ls])
        rendered = [name for name in variants if at_station(k, families[name], a.bracket_every, a.ambient_every)]
        lights_all.append({name: [l.to_json() for l in plans[name]] for name in rendered})
        targets_all.append(None if planner is None or planner.last is None else planner.last["targets"].tolist())  # L5: the pixel each flash aims at
        exposures = {}
        for name in rendered:
            polar = light.polar_state(name)
            diffuse, spec = r.shade_image(gb_fine, gb, plans[name], polar=polar)  # specular averaged over the pixel footprint
            hdr16 = (diffuse + spec).clamp(0, 60000).half()
            dif16 = diffuse.clamp(0, 60000).half()
            if not a.dry:
                submit(io.save, out / f"hdr/{name}/{k:06d}.nds", dict(hdr=hdr16.cpu().numpy()))
                if not a.no_diffuse:
                    submit(io.save, out / f"diffuse/{name}/{k:06d}.nds", dict(diffuse=dif16.cpu().numpy()))
                if polar:
                    submit(io.save, out / f"polar/{name}/{k:06d}.nds", dict(factor=r.analyser_map(gb, plans[name][0], polar).half().cpu().numpy()))
            # base variants: their own auto-exposure; brackets: the L0 camera of this frame, L0's exposure (times the family's factor)
            expo = None if families[name] == "base" else light.exposure_factor(name) * exposures["L0"]
            rgb, gt, mask, exposures[name] = sensors[name].expose(hdr16.float(), dif16.float(), hit, exposure=expo)
            if not a.dry:
                submit(io.save_png, out / f"rgb/{name}/{k:06d}.png", rgb)
                submit(io.save_png, out / f"gt/{name}/{k:06d}.png", gt)
                submit(io.save_png, out / f"mask/{name}/{k:06d}.png", mask)
            frames_of[name].append(k)
        frames_all.append(dict(exposure=exposures))
        c2w = pose["c2w"].numpy()
        tgt = np.asarray(pose["target"])
        poses_all.append(dict(
            target=pose["target"], lights={name: [light_entry(l, c2w, tgt) for l in plans[name]] for name in rendered},
            motion=None if k == 0 else camera.relative(poses[k - 1], pose) | dict(viewpoint_change_deg=camera.angular_distance(poses[k - 1], pose, torch.from_numpy(tgt).float())),
        ))
        if k % 64 == 0 or k == a.frames - 1:
            print(f"[{out.name}] frame {k + 1}/{a.frames}  {time.time() - t0:.0f}s", flush=True)
    while pending:  # flush before the JSON files so that a failed write surfaces here
        pending.popleft().result()
    pool.shutdown()
    io.save_json(out / "lights.json", dict(variants=variants, frames=lights_all, l5_targets=targets_all))
    io.save_json(out / "frames.json", dict(
        gain={name: sensors[name].gain.tolist() for name in variants}, frames=frames_all, frames_of=frames_of,
        exposure_rule={name: ("auto" if families[name] == "base" else "L0" if light.exposure_factor(name) == 1.0 else f"L0 x {light.exposure_factor(name)}") for name in variants},
    ))
    io.save_json(out / "light_pose.json", dict(
        unit="model radius = 1; camera frame: x right, y down, z forward",
        motion="frame k's camera pose in the frame of camera k-1: x_prev = R x_cur + t, i.e. c2w_k = c2w_(k-1) @ [[R, t], [0, 1]]",
        offaxis="offaxis_deg: the light's angle from the camera as seen from the look-at target (0 for the coaxial light); "
                "offaxis_centre_deg: its angle from the viewing axis as seen from the object centre, which the direction and "
                "polarisation brackets are placed by",
        frames=poses_all,
    ))
    if not a.dry:
        preview(out, "L0" if "L0" in variants else variants[0], picks)
        if brackets:
            preview_brackets(out, variants, frames_of)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"done{' (metadata only)' if a.dry else ''}: {a.frames} frames, {a.path}, {len(base)} base variants + {len(brackets)} brackets at every {a.bracket_every}th frame"
          f" ({sum(len(x) for x in frames_of.values())} frame-variants), {size / 2**30:.3f} GiB, {time.time() - t0:.0f}s -> {out}")


def _panel(out, variant, k):
    """The stored camera image with the highlight mask in red, as 8 bit."""
    rgb = io.load_png(out / f"rgb/{variant}/{k:06d}.png")
    mask = io.load_png(out / f"mask/{variant}/{k:06d}.png")[..., 0]
    red = np.stack([np.maximum(rgb[..., 0].astype(int), mask), rgb[..., 1] - (mask > 0) * 60, rgb[..., 2] - (mask > 0) * 60], -1)
    return np.clip(red, 0, 255).astype(np.uint8)


def preview(out, variant, picks):
    """Contact sheet: rgb | specular-free GT | highlight mask | log-tonemapped HDR, for a few frames."""
    rows = []
    for k in picks:
        rgb = io.load_png(out / f"rgb/{variant}/{k:06d}.png")
        gt = io.load_png(out / f"gt/{variant}/{k:06d}.png")
        hdr = io.load(out / f"hdr/{variant}/{k:06d}.nds")["hdr"].astype(np.float32)
        lum = np.maximum(hdr, 1e-4).max(0)
        tone = (np.log1p(50 * lum) / np.log1p(50 * max(lum.max(), 1e-3))).astype(np.float32) ** (1 / 2.2)
        rows.append(np.concatenate([rgb, gt, _panel(out, variant, k), np.stack([tone * 255] * 3, -1).astype(np.uint8)], 1))
    _sheet(rows).save(out / "preview.png")


def preview_brackets(out, variants, frames_of):
    """v2: one station frame with highlights, cropped to the object - the specular-free image, then the stored camera
    image of every variant that exists at that station (highlight mask in red), eight per row."""
    from PIL import Image, ImageDraw

    stations = sorted(set.intersection(*[set(frames_of[v]) for v in variants]))
    pick = None
    for k in stations:
        if (io.load_png(out / f"mask/L0/{k:06d}.png")[..., 0] > 127).sum() > 200:
            pick = k
            break
    if pick is None:
        return
    depth = io.load(out / f"gbuf/{pick:06d}.nds")["depth"][0] > 0
    ys, xs = np.nonzero(depth)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = int(0.08 * max(y1 - y0, x1 - x0)) + 1
    y0, y1, x0, x1 = max(y0 - m, 0), min(y1 + m, depth.shape[0]), max(x0 - m, 0), min(x1 + m, depth.shape[1])
    side = max(y1 - y0, x1 - x0)
    tiles = [("GT", io.load_png(out / f"gt/L0/{pick:06d}.png"))] + [(v, io.load_png(out / f"rgb/{v}/{pick:06d}.png")) for v in variants]
    mask = io.load_png(out / f"mask/L0/{pick:06d}.png")[..., 0] > 127
    tiles[0] = ("GT", np.where(mask[..., None], np.clip(tiles[0][1].astype(int) - 90, 0, 255).astype(np.uint8), tiles[0][1]))
    per, size = 8, 256
    rows = (len(tiles) + per - 1) // per
    sheet = Image.new("RGB", (per * size, rows * size), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    for i, (name, img) in enumerate(tiles):
        crop = np.zeros((side, side, 3), np.uint8)
        crop[: y1 - y0, : x1 - x0] = img[y0:y1, x0:x1]
        tile = Image.fromarray(crop).resize((size, size), Image.BOX)
        x, y = (i % per) * size, (i // per) * size
        sheet.paste(tile, (x, y))
        draw.text((x + 4, y + 3), name, fill=(255, 255, 0))
    sheet.save(out / "preview_brackets.png")


def _sheet(rows):
    from PIL import Image

    sheet = Image.fromarray(np.concatenate(rows, 0))
    scale = 2400 / sheet.width
    if scale < 1:
        sheet = sheet.resize((2400, int(sheet.height * scale)))
    return sheet


if __name__ == "__main__":
    main()
