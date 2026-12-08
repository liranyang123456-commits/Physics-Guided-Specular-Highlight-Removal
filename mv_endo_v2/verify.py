"""Acceptance checks on a generated sequence, using only the files on disk.

G1  ground-truth re-render: rebuild sampled frames from mesh.npz + poses.json + lights.json and compare with the stored
    hdr / diffuse buffers (float16 round trip included); and the sparse footprint shading the data is stored with
    against the full one (every pixel averaged over its footprint);
G2  linearity: specular = hdr - diffuse is non-negative, and doubling a light doubles both lobes;
G3  exposure: the specular-free camera image clips in few object pixels; in rgb, saturation sits inside the mask;
G4  opaque geometry: depth is finite and positive on the object, and the apparent size follows 1 / distance;
S   sensor replay: re-running the camera without noise on the stored buffers reproduces the stored exposures, GT and
    masks exactly and the stored rgb up to the noise;
L   every frame has a light in every variant that exists at it.
G1-G4 run on every variant at the frames where it exists (v2: the brackets at the station frames only).  The clipping
gates of G3 apply to the base variants only: the bright intensity brackets clip by design, and the direction and
polarisation brackets are taken at the L0 exposure, which is not theirs.

v2:
V1  intensity brackets: hdr(I) / hdr(L0) is the factor, and the stored exposure is L0's;
V2  polarisation brackets: `par` keeps more specular than `perp` at every station, the two sum to twice the
    unpolarised specular of the same light (the direction bracket of that angle, where it exists), and the diffuse
    lobe is that bracket's;
V3  direction brackets: the share of the L0 highlight pixels that are unspoiled (outside the mask, unsaturated) in at
    least one direction bracket of the station, per off-axis angle and over all of them;
V4  light poses: the coaxial light on the axis, the direction and polarisation brackets at their nominal angle as seen from the
    object centre (the angle they are placed by; the look-at target of the video path drifts, so seen from the target the
    same lamp is up to about 2 degrees off), the stored rotations orthogonal;
V5  recoverability (recover.json, when recover.py has run); for the video path a gate: what a change of viewpoint
    under the coaxial light alone recovers.

Also reports an inventory, writes verify_report.json with a `gates` dict, and exits with 1 when a gate fails.

Run (WSL, after ``source env.sh``):  python -I -u verify.py <sequence dir> [--frames 16] [--replay 64]
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvds import io, light, render, sensor  # noqa: E402
from mvds.reader import Sequence  # noqa: E402


def psnr(a, b, mask, peak=1.0):
    if peak <= 0 or not bool(mask.any()):  # nothing to compare: an empty frame must not pass as a perfect one
        return 0.0
    err = float(((a - b) ** 2).sum(0)[mask].mean())
    return 10 * np.log10(peak**2 / max(err, 1e-30))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("root")
    p.add_argument("--frames", type=int, default=16, help="number of evenly spaced frames for G1-G4")
    p.add_argument("--replay", type=int, default=64, help="number of first frames for the sensor replay")
    p.add_argument("--mem-fraction", type=float, default=0.3)
    a = p.parse_args()
    dev = torch.device("cuda")
    seq = Sequence(a.root)
    n, (h, w), variants = len(seq), seq.res, seq.variants
    v2 = seq.meta.get("format_version", "0.2.0") >= "0.3.0"
    base = [v for v in variants if light.family(v) == "base"]
    rep = dict(root=str(seq.root), frames=n, variants=variants, format=seq.meta.get("format_version"))
    r = render.MeshRenderer(seq.scene(), dev, a.mem_fraction)
    K = torch.tensor(seq.K, dtype=torch.float32, device=dev)
    ks = sorted(set(np.linspace(0, n - 1, min(n, a.frames)).round().astype(int).tolist()))
    every = seq.meta.get("brackets", {}).get("every", 8)
    has_brackets = any(light.family(v) != "base" for v in variants)
    stations = sorted(set(range(0, n, every)) | set(ks)) if has_brackets else list(ks)  # every frame that can hold brackets
    render_k = set(stations[: a.frames + 8]) if has_brackets else set(stations)  # ... of which the first are re-rendered

    # ---- G1 / G2 / G3 / G4 on the stored files
    g1, g2_neg, g2_lin, g3, g4, sparse = [], [], [], [], [], []
    v1_rows, v2_rows, v3_rows, v3_any = [], [], [], []
    for k in stations:
        g = seq.gbuf(k)
        obj_np = g["depth"][0] > 0
        obj = torch.from_numpy(obj_np).to(dev)
        gb = gb_fine = None
        if k in render_k:
            gb, gb_fine = r.frame(seq.c2w(k).to(dev), K, w, h)  # as generate.py: coarse G-buffer + the fine grid it is cut from
            stored_depth = g["depth"][0][obj_np]
            g4.append(dict(frame=k, dist=seq.distance(k), pixels=int(obj.sum()), size_x_dist=float(obj.sum()) ** 0.5 * seq.distance(k),
                           depth_min=float(stored_depth.min()), depth_max=float(stored_depth.max()),
                           depth_matches=bool(np.abs(stored_depth - gb["depth"][0][obj].cpu().numpy()).max() < 2e-4)))
        here = [v for v in variants if seq.has(k, v)]
        stored, clean = {}, {}
        for v in here:
            fam, polar = light.family(v), light.polar_state(v)
            hdr_s, dif_s = torch.from_numpy(seq.hdr(k, v)).to(dev), torch.from_numpy(seq.diffuse(k, v)).to(dev)
            stored[v] = (hdr_s, dif_s)
            peak = float(hdr_s.amax())
            # ---- G3 on the stored camera images (8-bit: saturated = some channel >= 250; one clipped channel is a
            # lost measurement there, and on reddish tissue the red channel clips long before the others)
            gt8, rgb8, m = io.load_png(seq.root / f"gt/{v}/{k:06d}.png"), io.load_png(seq.root / f"rgb/{v}/{k:06d}.png"), seq.mask(k, v)
            o = obj_np
            gt_clip, rgb_clip = (gt8 >= 250).any(-1), (rgb8 >= 250).any(-1)
            clean[v] = ~m & ~rgb_clip  # unspoiled: outside the highlight mask and not saturated in any channel
            g3.append(dict(frame=k, variant=v, family=fam, gt_clip=float(gt_clip[o].mean()), rgb_clip=float(rgb_clip[o].mean()),
                           rgb_clip_in_mask=float(rgb_clip[o & m].mean()) if (o & m).any() else 0.0,
                           rgb_clip_outside_mask=float(rgb_clip[o & ~m].mean()) if (o & ~m).any() else 0.0,
                           highlight_fraction=float(m[o].mean()) if o.any() else 0.0,
                           exposure=seq.exposure(k, v), hdr_max=peak, diffuse_p99=float(np.percentile(dif_s.amax(0)[obj].cpu().numpy(), 99))))
            if k not in render_k:
                continue
            ls = [light.Light(**d) for d in seq.light(k, v)]
            dif, spe = r.shade_image(gb_fine, gb, ls, polar=polar)
            full_d, full_s = r.shade_full(gb_fine, ls, polar=polar, tiles=2)  # the reference: every pixel footprint-averaged (no sparse path), tile by tile
            diff = ((dif - full_d).abs() + (spe - full_s).abs()).amax(0)
            rel = diff / (full_d + full_s).amax(0).clamp(min=1e-6)
            sparse.append(dict(frame=k, variant=v, over_peak=float(diff[obj].max() / (full_d + full_s).amax()),  # in radiance relative to the frame peak
                               pixels_over_2pct=int((rel[obj] > 0.02).sum())))  # ... and pixels off by more than 2 % of their own radiance
            dif2 = r.shade_image(gb_fine, gb, [replace(l, intensity=2 * l.intensity, ambient=tuple(2 * np.array(l.ambient))) for l in ls], polar=polar)[0]
            g1.append(dict(frame=k, variant=v, hdr_psnr=psnr(hdr_s, dif + spe, obj, peak), diffuse_psnr=psnr(dif_s, dif, obj, peak)))
            g2_neg.append(float(((hdr_s - dif_s)[:, obj] / peak < -1e-3).float().mean()))
            lit = obj & (dif.amax(0) > 1e-3 * peak)
            lit = lit if bool(lit.any()) else obj & (dif.amax(0) > 0)  # a sharp highlight can outshine every diffuse pixel by 1000x
            g2_lin.append(float((((dif2 - 2 * dif).abs() / dif.clamp(min=1e-6))[:, lit]).max()) if bool(lit.any()) else 0.0)
        if not v2 or "L0" not in stored:
            continue
        # ---- v2 brackets of this station, from the stored files
        h0, d0 = stored["L0"]
        lit = d0.amax(0) > 1e-4 * float(d0.amax())  # where the light reaches: the ratio is meaningless on unlit pixels
        energy = lambda u: float((stored[u][0] - stored[u][1]).amax(0)[obj].clamp(min=0).sum())  # noqa: E731  specular energy over the object
        hl0 = seq.mask(k, "L0") & obj_np
        for v in here:
            fam = light.family(v)
            if fam == "intensity":
                f = int(v[1:]) / 100.0
                v1_rows.append(dict(frame=k, variant=v, factor=f, max_rel_err=float((stored[v][0][:, lit] / (f * h0[:, lit]).clamp(min=1e-12) - 1).abs().amax()),
                                    exposure_ratio=seq.exposure(k, v) / seq.exposure(k, "L0")))
            elif fam == "polar":
                m_ = light._POLAR.match(v)
                u = f"D{m_[1]}a"  # the same light without an analyser
                v2_rows.append(dict(frame=k, variant=v, angle=int(m_[1]), state=m_[2], specular=energy(v), unpolarised=energy(u) if u in stored else None,
                                    diffuse_rel_err=float((((stored[v][1] - stored[u][1]).abs() / stored[u][1].clamp(min=1e-8))[:, lit]).max()) if u in stored else None,  # the same lamp: the same diffuse
                                    highlight=float(seq.mask(k, v)[obj_np].mean())))
            elif fam == "direction" and hl0.any():
                same = [u for u in here if light.family(u) == "direction" and u[1:-1] == v[1:-1]]
                v3_rows.append(dict(frame=k, angle=int(v[1:-1]), share=float((hl0 & np.logical_or.reduce([clean[u] for u in same])).sum() / hl0.sum()), highlight_pixels=int(hl0.sum())))
        dirs = [v for v in here if light.family(v) == "direction"]
        if hl0.any() and dirs:
            v3_any.append(float((hl0 & np.logical_or.reduce([clean[v] for v in dirs])).sum() / hl0.sum()))
    rep["G1_re_render"] = dict(min_hdr_psnr=min(x["hdr_psnr"] for x in g1), min_diffuse_psnr=min(x["diffuse_psnr"] for x in g1), frames=g1)
    rep["G1_sparse_footprint"] = dict(max_over_peak=max(x["over_peak"] for x in sparse), max_pixels_over_2pct=max(x["pixels_over_2pct"] for x in sparse),
                                      frames=sparse)  # the stored shading against the full footprint average
    rep["G2_linearity"] = dict(max_negative_specular_fraction=max(g2_neg), max_relative_error_when_doubling=max(g2_lin))
    g3_base = [x for x in g3 if x["family"] == "base"]
    g3_br = {}
    for x in g3:
        if x["family"] != "base":
            d = g3_br.setdefault(x["family"], dict(gt_clip=0.0, rgb_clip=0.0, rgb_clip_outside_mask=0.0))
            d["gt_clip"], d["rgb_clip"], d["rgb_clip_outside_mask"] = max(d["gt_clip"], x["gt_clip"]), max(d["rgb_clip"], x["rgb_clip"]), max(d["rgb_clip_outside_mask"], x["rgb_clip_outside_mask"])
    rep["G3_exposure"] = dict(max_gt_clip_fraction=max(x["gt_clip"] for x in g3_base), max_rgb_clip_outside_mask=max(x["rgb_clip_outside_mask"] for x in g3_base),
                              max_rgb_clip_in_mask=max(x["rgb_clip_in_mask"] for x in g3_base), brackets=g3_br, frames=g3)
    sizes = [x["size_x_dist"] for x in g4]
    rep["G4_geometry"] = dict(depth_all_positive=min(x["depth_min"] for x in g4) > 0, depth_matches_stored=all(x["depth_matches"] for x in g4),
                              size_times_distance_min=min(sizes), max=max(sizes), frames=g4)

    # ---- S: sensor replay (sequential: the auto-exposure loop has memory).  Each variant with its own seed as in
    # generate.py; brackets at the L0 exposure times their factor.
    known = {f.name for f in fields(sensor.SensorConfig)}
    cfg = replace(sensor.SensorConfig(**{k: x for k, x in seq.meta["sensor"].items() if k in known}), shot_noise=0.0, read_noise=0.0)
    color = seq.meta["light"]["colour"]
    seed = 1000 * seq.meta["material"]["seed"]
    sensors = {v: sensor.Sensor(cfg, color, seed + i, dev) for i, v in enumerate(base)}
    for j, v in enumerate(v for v in variants if v not in base):  # the brackets as in generate.py: the L0 camera's gain, a noise of their own
        sensors[v] = sensor.Sensor(cfg, color, seed + len(base) + j, dev)
        sensors[v].gain = sensors["L0"].gain
    rule = seq.frames.get("exposure_rule", {})
    rep_s = dict(exposure_max_rel_err=0.0, rule_max_rel_err=0.0, gt_identical=True, mask_identical=True, min_rgb_psnr=1e9, frames=min(n, a.replay), images=0)
    for k in range(min(n, a.replay)):
        obj = torch.from_numpy(seq.gbuf(k)["depth"][0] > 0).to(dev)
        for v in [v for v in variants if seq.has(k, v)]:
            hdr = torch.from_numpy(seq.hdr(k, v)).to(dev)
            dif = torch.from_numpy(seq.diffuse(k, v)).to(dev)
            given = None if rule.get(v, "auto") == "auto" else light.exposure_factor(v) * seq.exposure(k, "L0")
            if given is not None:
                rep_s["rule_max_rel_err"] = max(rep_s["rule_max_rel_err"], abs(seq.exposure(k, v) / given - 1))
            rgb0, gt0, m0, expo = sensors[v].expose(hdr, dif, obj, exposure=given)
            stored_gt = np.round(seq.gt(k, v).transpose(1, 2, 0) * 255).astype(int)
            rep_s["exposure_max_rel_err"] = max(rep_s["exposure_max_rel_err"], abs(expo / seq.exposure(k, v) - 1))
            rep_s["gt_identical"] &= bool(np.abs(gt0.astype(int) - stored_gt).max() <= 1)
            rep_s["mask_identical"] &= bool(np.array_equal(m0[..., 0] > 127, seq.mask(k, v)))
            got = torch.from_numpy(rgb0).to(dev).permute(2, 0, 1).float() / 255.0
            rep_s["min_rgb_psnr"] = min(rep_s["min_rgb_psnr"], psnr(got, torch.from_numpy(seq.rgb(k, v)).to(dev), obj))
            rep_s["images"] += 1
    rep["S_sensor_replay"] = rep_s

    # ---- the brackets of a station are separate takes: their noise must not be one and the same draw.  Correlation of
    # the residuals (rgb - gt) of the first bracket with every other one, outside both highlight masks.
    corr = 0.0
    if v2 and any(v not in base for v in variants):
        for k in range(0, min(n, a.replay), max(seq.meta.get("brackets", {}).get("every", 8), 1)):
            here = [v for v in variants if v not in base and seq.has(k, v)]
            if len(here) < 2:
                continue
            res = {v: io.load_png(seq.root / f"rgb/{v}/{k:06d}.png").astype(np.float32) - io.load_png(seq.root / f"gt/{v}/{k:06d}.png").astype(np.float32) for v in here}
            m = {v: seq.mask(k, v) for v in here}
            for v in here[1:]:
                ok = seq.gbuf(k)["depth"][0] > 0
                for u in (here[0], v):
                    ok &= ~m[u] & ~(io.load_png(seq.root / f"rgb/{u}/{k:06d}.png") >= 250).any(-1)
                a_, b_ = res[here[0]][ok].ravel(), res[v][ok].ravel()
                if a_.size > 1000:
                    corr = max(corr, abs(float((a_ * b_).sum() / max(np.sqrt((a_**2).sum() * (b_**2).sum()), 1e-12))))
        rep_s["bracket_noise_correlation_max"] = corr
        gates_bracket_noise = corr <= 0.3
    else:
        gates_bracket_noise = True

    # ---- L: every frame has a light in every variant that exists at it
    without = {v: sum(1 for k, fr in enumerate(seq.lights["frames"]) if len(fr.get(v, [])) == 0 and seq.has(k, v)) for v in variants}
    rep["L_lights"] = dict(frames_without_lights=without)

    gates = dict(
        re_render=rep["G1_re_render"]["min_hdr_psnr"] >= 50,
        sparse_footprint=rep["G1_sparse_footprint"]["max_over_peak"] <= 0.05 and rep["G1_sparse_footprint"]["max_pixels_over_2pct"] <= 25,
        linearity=rep["G2_linearity"]["max_negative_specular_fraction"] <= 1e-4,
        gt_unclipped=rep["G3_exposure"]["max_gt_clip_fraction"] <= 0.02,
        saturation_outside_mask=rep["G3_exposure"]["max_rgb_clip_outside_mask"] <= 5e-3,
        geometry=rep["G4_geometry"]["depth_all_positive"] and rep["G4_geometry"]["depth_matches_stored"],
        sensor_replay=rep_s["gt_identical"] and rep_s["mask_identical"],
        bracket_noise_independent=gates_bracket_noise,
        lights_every_frame=sum(without.values()) == 0,
    )

    if v2:
        # ---- V1 / V2 / V3 / V4 / V5
        rep["V1_intensity"] = dict(max_rel_err=max((x["max_rel_err"] for x in v1_rows), default=None), max_exposure_ratio_error=max((abs(x["exposure_ratio"] - 1) for x in v1_rows), default=None), frames=v1_rows)
        polar = {}
        for x in v2_rows:
            polar.setdefault((x["frame"], x["angle"]), {})[x["state"]] = x
        both = [p for p in polar.values() if "par" in p and "perp" in p]
        order_ok = all(p["par"]["specular"] >= p["perp"]["specular"] and p["par"]["highlight"] >= p["perp"]["highlight"] for p in both)
        sums = [abs(p["par"]["specular"] + p["perp"]["specular"] - 2 * p["par"]["unpolarised"]) / (2 * p["par"]["unpolarised"]) for p in both if p["par"]["unpolarised"]]
        dif = [x["diffuse_rel_err"] for x in v2_rows if x["diffuse_rel_err"] is not None]
        rep["V2_polarisation"] = dict(par_over_perp_min=min((p["par"]["specular"] / max(p["perp"]["specular"], 1e-12) for p in both), default=None),
                                      par_keeps_more_than_perp=order_ok, stations=len(both), sum_vs_unpolarised_max_rel_err=max(sums, default=None),
                                      diffuse_vs_unpolarised_max_rel_err=max(dif, default=None), rows=v2_rows)
        angles = sorted({x["angle"] for x in v3_rows})
        rep["V3_direction"] = dict(by_angle={b: float(np.mean([x["share"] for x in v3_rows if x["angle"] == b])) for b in angles},
                                   any_angle=float(np.mean(v3_any)) if v3_any else None, min_any=float(min(v3_any)) if v3_any else None, frames=v3_rows)
        if seq.light_poses is not None:
            off_coax = max(abs(fr["lights"]["L0"][0]["offaxis_deg"]) for fr in seq.light_poses["frames"] if "L0" in fr["lights"])
            off_dir, off_target, off_stored = 0.0, 0.0, 0.0
            for k, fr in enumerate(seq.light_poses["frames"]):
                c2w = np.asarray(seq.poses[k]["c2w"])
                for v, ls in fr["lights"].items():
                    if light.bracket_angle(v) is None:
                        continue
                    for e in ls:
                        from_centre = light.offaxis_from_centre(c2w[:3, :3].T @ c2w[:3, 3] + np.asarray(e["position_cam"]))  # the lamp, as placed
                        off_dir = max(off_dir, abs(from_centre - light.bracket_angle(v)))
                        off_target = max(off_target, abs(e["offaxis_deg"] - light.bracket_angle(v)))
                        off_stored = max(off_stored, abs(e.get("offaxis_centre_deg", from_centre) - from_centre))
            orth, replay = 0.0, 0.0
            for k in range(1, n):  # the stored motion must carry frame k-1's camera onto frame k's: c2w_k = c2w_(k-1) @ [R | t]
                mo = seq.light_poses["frames"][k]["motion"]
                if mo is None:
                    continue
                R = np.asarray(mo["R"])
                orth = max(orth, float(np.abs(R @ R.T - np.eye(3)).max()))
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = R, np.asarray(mo["t"])
                replay = max(replay, float(np.abs(np.asarray(seq.poses[k - 1]["c2w"]) @ T - np.asarray(seq.poses[k]["c2w"])).max()))
            rep["V4_light_poses"] = dict(coaxial_offaxis_max_deg=off_coax, direction_angle_error_max_deg=off_dir,
                                         direction_angle_from_target_deviation_max_deg=off_target, stored_centre_angle_error_max_deg=off_stored,
                                         rotation_orthogonality_error=orth, motion_replay_max_err=replay)
        else:
            rep["V4_light_poses"] = dict(coaxial_offaxis_max_deg=1e9, direction_angle_error_max_deg=1e9, direction_angle_from_target_deviation_max_deg=1e9,
                                         stored_centre_angle_error_max_deg=1e9, rotation_orthogonality_error=1.0, motion_replay_max_err=1.0)
        gates |= dict(bracket_exposure_rule=rep_s["rule_max_rel_err"] <= 1e-6, light_poses=rep["V4_light_poses"]["coaxial_offaxis_max_deg"] <= 0.5
                      and rep["V4_light_poses"]["direction_angle_error_max_deg"] <= 0.5 and rep["V4_light_poses"]["stored_centre_angle_error_max_deg"] <= 1e-3
                      and rep["V4_light_poses"]["rotation_orthogonality_error"] <= 1e-4 and rep["V4_light_poses"]["motion_replay_max_err"] <= 1e-5)
        if v1_rows:
            gates["intensity_ratio"] = rep["V1_intensity"]["max_rel_err"] <= 0.02
        if both:
            gates["polarisation"] = order_ok and max(sums, default=0.0) <= 0.1 and max((x["diffuse_rel_err"] for x in v2_rows if x["diffuse_rel_err"] is not None), default=0.0) <= 0.01
        if v3_any:
            gates["direction_recoverable"] = rep["V3_direction"]["any_angle"] >= 0.95
        if (seq.root / "recover.json").exists():
            rec = io.load_json(seq.root / "recover.json")
            rep["V5_recoverability"] = {k: rec[k] for k in ("reference_frames", "highlight_pixels", "saturated_highlight_pixels", "highlight_recoverable", "saturated_highlight_recoverable")}
            if seq.path == "video" and rec["highlight_pixels"] > 0:
                gates["viewpoint_recoverable_video"] = rec["highlight_recoverable"]["by_viewpoint_under_L0"] >= 0.95
    rep["gates"] = gates

    # ---- inventory
    inv = {}
    for v in variants:
        ex = [seq.exposure(k, v) for k in seq.frames_of[v]]
        rows = [x for x in g3 if x["variant"] == v]
        inv[v] = dict(frames=len(ex), family=light.family(v), exposure_first=ex[0], exposure_last=ex[-1],
                      highlight_fraction_mean=float(np.mean([x["highlight_fraction"] for x in rows])), highlight_fraction_max=float(np.max([x["highlight_fraction"] for x in rows])),
                      rgb_clip_max=float(np.max([x["rgb_clip"] for x in rows])), gt_clip_max=float(np.max([x["gt_clip"] for x in rows])))
    bytes_by = {}
    for folder in ("gbuf", "hdr", "diffuse", "rgb", "gt", "mask", "polar", "recover"):
        if (seq.root / folder).exists():
            bytes_by[folder] = round(sum(f.stat().st_size for f in (seq.root / folder).rglob("*") if f.is_file()) / 2**20, 1)  # MiB in total
    rep["inventory"] = dict(variants=inv, MiB_total=bytes_by, total_GiB=round(sum(bytes_by.values()) / 1024, 3), vertices=int(seq.meta["scene"]["vertices"]),
                            faces=int(seq.meta["scene"]["faces"]), regions=seq.meta["scene"]["regions"], path=seq.path)

    io.save_json(seq.root / "verify_report.json", rep)
    print(f"sequence {seq.root.name}: {n} frames x {len(variants)} variants ({len(base)} base), path {seq.path}, {seq.meta['scene']['kind']} ({seq.meta['scene']['vertices']} vertices)")
    print(f"G1 re-render      : hdr PSNR >= {rep['G1_re_render']['min_hdr_psnr']:.1f} dB, diffuse PSNR >= {rep['G1_re_render']['min_diffuse_psnr']:.1f} dB over {len(render_k)} frames")
    print(f"G1 sparse shading : stored shading vs full pixel-footprint average differs by <= {rep['G1_sparse_footprint']['max_over_peak']:.2e} of the frame peak; "
          f"up to {rep['G1_sparse_footprint']['max_pixels_over_2pct']} pixels per frame off by > 2 % of their own radiance")
    print(f"G2 linearity      : negative specular fraction <= {rep['G2_linearity']['max_negative_specular_fraction']:.2e}; doubling error <= {rep['G2_linearity']['max_relative_error_when_doubling']:.1e}")
    print(f"G3 exposure (base): GT clip <= {rep['G3_exposure']['max_gt_clip_fraction']:.4%}; rgb saturation outside mask <= {rep['G3_exposure']['max_rgb_clip_outside_mask']:.4%}, inside mask up to {rep['G3_exposure']['max_rgb_clip_in_mask']:.1%}")
    if g3_br:
        print("G3 brackets       : " + "; ".join(f"{fam}: GT clip <= {d['gt_clip']:.1%}, rgb saturated <= {d['rgb_clip']:.1%} (outside the mask <= {d['rgb_clip_outside_mask']:.1%})" for fam, d in g3_br.items()))
    print(f"G4 geometry       : depth positive {rep['G4_geometry']['depth_all_positive']}, stored depth matches {rep['G4_geometry']['depth_matches_stored']}, sqrt(pixels) x distance in [{rep['G4_geometry']['size_times_distance_min']:.1f}, {rep['G4_geometry']['max']:.1f}]")
    print(f"S  sensor replay  : exposure rel err <= {rep_s['exposure_max_rel_err']:.1e}, rule err <= {rep_s['rule_max_rel_err']:.1e}, GT identical {rep_s['gt_identical']}, mask identical {rep_s['mask_identical']}, rgb PSNR >= {rep_s['min_rgb_psnr']:.1f} dB (noise only), {rep_s['images']} images"
          + (f"; bracket noise correlation <= {rep_s['bracket_noise_correlation_max']:.3f}" if "bracket_noise_correlation_max" in rep_s else ""))
    print(f"L  lights         : frames without any light per variant {without}")
    if v2:
        if v1_rows:
            print(f"V1 intensity      : hdr ratio error <= {rep['V1_intensity']['max_rel_err']:.5f}, exposure ratio error <= {rep['V1_intensity']['max_exposure_ratio_error']:.1e} over {len(v1_rows)} bracket frames")
        if both:
            print(f"V2 polarisation   : par / perp specular energy >= {rep['V2_polarisation']['par_over_perp_min']:.2f}, par keeps more at every station: {order_ok}, "
                  f"par + perp vs twice the unpolarised specular: rel error <= {rep['V2_polarisation']['sum_vs_unpolarised_max_rel_err']}, "
                  f"diffuse vs the unpolarised bracket: rel error <= {rep['V2_polarisation']['diffuse_vs_unpolarised_max_rel_err']} ({len(both)} station x angle checks)")
        if angles:
            print("V3 direction      : L0 highlights unspoiled in at least one bracket of the angle: " + ", ".join(f"{b} deg {s:.1%}" for b, s in rep["V3_direction"]["by_angle"].items())
                  + f"; any angle {rep['V3_direction']['any_angle']:.1%} (worst station {rep['V3_direction']['min_any']:.1%}, {len(v3_any)} stations)")
        print(f"V4 light poses    : coaxial off-axis <= {rep['V4_light_poses']['coaxial_offaxis_max_deg']:.3f} deg, bracket angle error from the object centre <= "
              f"{rep['V4_light_poses']['direction_angle_error_max_deg']:.3f} deg (stored field: {rep['V4_light_poses']['stored_centre_angle_error_max_deg']:.1e}; "
              f"seen from the look-at target the lamps are up to {rep['V4_light_poses']['direction_angle_from_target_deviation_max_deg']:.2f} deg off), "
              f"rotation error {rep['V4_light_poses']['rotation_orthogonality_error']:.1e}, motion replay error {rep['V4_light_poses']['motion_replay_max_err']:.1e}")
        if "V5_recoverability" in rep:
            print(f"V5 recoverability : {rep['V5_recoverability']['highlight_recoverable']}")
    for v in variants:
        x = inv[v]
        print(f"   {v:<7} [{x['family']:<9}] {x['frames']:3d} frames: exposure {x['exposure_first']:.3f} -> {x['exposure_last']:.3f}, highlight fraction mean {x['highlight_fraction_mean']:.3%} max {x['highlight_fraction_max']:.3%}, "
              f"rgb saturated <= {x['rgb_clip_max']:.2%}, GT clipped <= {x['gt_clip_max']:.2%}")
    print(f"storage: {sum(bytes_by.values()) / 1024:.3f} GiB {bytes_by}")
    print(f"peak GPU memory of this check: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    failed = [k for k, ok in gates.items() if not ok]
    print("GATES", "PASS" if not failed else f"FAIL {failed}")
    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()
