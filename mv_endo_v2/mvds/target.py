"""Targeted illumination (light variant L5).

With the pose known, a light can be steered so that a chosen surface point is observed in its specular configuration:
for a point with normal n seen from direction v, the mirror direction l = 2 (n.v) n - v is where the light must lie.

Targets are the surface points sampled by pixel centres (position, normal and view direction from the G-buffer), not
mesh vertices: a specular lobe of a glossy surface is narrower than a vertex spacing, so aiming at a vertex would miss
the sampled point.  Every frame, K pixels that dominate their triangle, are seen within `max_incidence_deg` of normal
incidence, are not already highlighted by the coaxial light (wherever it raises more than `occupied` of the diffuse
radiance: judged at the pixel centre where its lobe is resolved, and by an upper bound over the pixel where the lobe
is narrower than one - on smooth patches the tail of the coaxial lobe is still of the order of the diffuse several
lobe widths out), and belong to the patches with the fewest specular observations so far are picked (need first, ties
at random, then spread apart on the surface over the `pool * K` least observed candidates; with `separation` > 0, no
two of them closer together in the image than that, since a flash is as far from its target as the camera is and
every point that shares the target's normal within such a neighbourhood sees it under its mirror direction too - which
is off by default, because a frame whose unobserved patches lie together would lose most of its flashes; the lobes of
the other variants' lights of each frame are booked as observations before the choice); one point light is placed on
each target's mirror direction, as far from it as the camera is.

The intensity of each flash is set so that the specular it raises at its target is `ratio` times the diffuse radiance
there, as averaged over the pixel footprint.  The flash must also fit the camera: the exposure is forecast with the
rule of the variant's simulated camera from the shading at the pixel centres, and in every channel what the flash
adds at its target - its highlight, and on a rough patch as much diffuse again - may use at most `headroom` of the
range that the exposure leaves above what the pixel already carries: its diffuse, and the specular that the fill and
the other flashes raise there, since the lobes of neighbouring targets overlap on rough patches.  The rest of that
range is what the other flashes may pour into the pixel: a flash that saturated a neighbouring target's pixel would
switch that target's own flash off, which may add nothing above the ceiling.  So nothing is added above the level
`ceiling`, below which the stored image is unsaturated, at any target.  A smooth patch gets a faint flash (a
full one would saturate its highlight, which leaves nothing to measure) and a bright patch a moderate one; a matte
patch takes the brightest allowed, where the specular stays a fraction of the diffuse whatever the light.  Without a
camera, `ratio` is the only bound.

A coaxial fill light at the camera, which also carries the ambient irradiance, gives the frame the median luminance
of the frame lit by the main light alone, whatever the flashes add; and when the flashes make the frame's median
luminance more than `brightest` times that (as flashes close to a fold do), the brightest of them are lowered to a
common level until it is not.
The exposure of the L5 frames therefore follows the same course as L0's; balancing power instead would let a frame of
bright flashes or a frame of a full fill light expose the targets to near saturation, where no highlight can be
added, or expose the frame several times darker than L0's around a few hot pools.

The strength of a flash is bounded by the power of the main light, `max_intensity` times it.  A flash stands as far
from its target as the camera does and the main light from the surface, so the ratio of the flash's to the main
light's irradiance, and with it the intensity a target needs in these units, does not depend on the distance.  The
flashes of a frame sum to at most `budget` times the main light (the largest are lowered until they fit): a bound on
how much brighter than an L0 frame an L5 frame can be.

This raises the number of patches with a specular-configuration observation, which random or fixed tilts cannot do
for glossy surfaces.  The lights are not shadow-tested: one may lie behind other geometry, which the analytic
renderer ignores.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import light, render
from . import sensor as sensor_mod


@dataclass
class TargetConfig:
    per_frame: int = 32  # flashes per frame (K), at most
    radius: float = 0.004  # flash source radius in model radii: small, so that the material roughness stays resolvable
    max_incidence_deg: float = 45.0  # only surface points seen within this angle of normal incidence are targeted
    pool: int = 16  # candidate pool size, per flash
    separation: float = 0.0  # if > 0, no two targets of a frame closer than this in the image (pixels); off: a frame whose unobserved patches lie together would lose most of its flashes
    occupied: float = 0.1  # no target where the coaxial light already raises this fraction of the diffuse radiance
    ratio: float = 0.35  # specular aimed for at each target, relative to the diffuse radiance there
    max_intensity: float = 1.0  # per flash, in units of the main light's power
    rounds: int = 4  # intensity re-balancing rounds (the fill and the other flashes add radiance)
    budget: float = 3.0  # largest total flash power of a frame, in units of the main light's power
    brightest: float = 1.25  # largest ratio of an L5 frame's median luminance to that of the frame under the main light alone
    headroom: float = 0.7  # share of the range that the exposure leaves above a target's pixel, channel by channel, for its flash; the rest is what other flashes may pour into it
    ceiling: float = 0.95  # level a highlight may reach at most (display units); the stored images saturate at 250 / 255
    min_ratio: float = 0.08  # a flash counts as an observation when its highlight is at least this fraction of the diffuse


def farthest_points(points, k, close=None):
    """Greedy farthest-point sampling on the host: `k` indices into `points` (P, 3), starting from the first.  With
    `close` (P, P), a point too close to one already picked is left out; fewer than `k` indices come back when such
    points run out."""
    d2 = ((points[:, None] - points[None]) ** 2).sum(-1)
    pick, dmin = [0], d2[0]
    alive = None
    if close is not None:
        alive = np.ones(len(points), bool)
        alive[0] = False
        alive &= ~close[0]
    for _ in range(1, min(k, len(points))):
        if alive is None:
            pick.append(int(dmin.argmax()))
        else:
            left = np.flatnonzero(alive)
            if left.size == 0:
                break
            j = int(left[np.argmax(dmin[left])])
            pick.append(j)
            alive[j] = False
            alive &= ~close[j]
        dmin = np.minimum(dmin, d2[pick[-1]])
    return pick


def water_fill(x, cap):
    """Lower the largest entries of `x` until they sum to at most `cap`: x_i -> min(x_i, t), t solving sum min(x_i, t) = cap."""
    xs, _ = torch.sort(x)
    before = torch.cumsum(xs, 0) - xs  # sum of the entries below each sorted entry
    count = torch.arange(1, x.numel() + 1, device=x.device, dtype=x.dtype)
    t = (cap - before) / (x.numel() + 1 - count)  # level if it falls between xs[j - 1] and xs[j]
    nxt = torch.cat([xs[1:], torch.full_like(xs[:1], float("inf"))])
    valid = (t >= xs) & (t < nxt)
    return torch.minimum(x, torch.where(valid.any(), t[valid].amax(), torch.full_like(x, float("inf"))))


class TargetedLights:
    def __init__(self, scene, cfg: TargetConfig, device):
        self.cfg = cfg
        self.faces = torch.from_numpy(scene.faces).long().to(device)
        self.n = len(scene.verts)
        self.device = device
        self.observed = torch.zeros(self.n, device=device)  # specular-configuration observations so far, per vertex
        self.rng = torch.Generator(device=device).manual_seed(0)  # breaks ties between equally unobserved patches
        self.last = None  # the last planned frame: what its lights were planned against (diagnostics)

    def plan(self, gb, fine, pose, lcfg, sensor=None, credit=()):
        """The lights of one frame: [fill, flash_1, ..., flash_K].  `sensor` is the variant's simulated camera: its
        exposure rule forecasts this frame's exposure, which bounds the flashes; without it `ratio` is the only bound.
        The lobes of the point lights in `credit` (the other variants' lights of the same frame) are booked as
        observations before the targets are chosen."""
        self.last = None
        hit = gb["hit"]
        h, w = hit.shape
        dev = self.device
        cam = pose["c2w"][:3, 3].to(dev)
        d, inten, col = pose["dist"], lcfg.intensity, light.blackbody(lcfg.temperature)
        amb = col * lcfg.ambient / (1 - lcfg.ambient) * inten / d**2
        col_t = torch.tensor(col, dtype=torch.float32, device=dev).view(3, 1, 1)
        amb_t = torch.tensor(amb, dtype=torch.float32, device=dev)

        # The frame as a whole, shaded at the pixel centres: every light's radiance at unit intensity, light x pixel,
        # (3, L, N).  It is linear in the intensities, so a round combines the maps without shading again.  The fill
        # light comes first: its lobe decides which pixels are not worth a target.
        flatc = {key: gb[key].reshape(gb[key].shape[0], 1, -1) for key in render.SHADING_KEYS}
        flatc["hit"] = hit.reshape(1, -1)
        on = hit.reshape(-1)
        d_amb = flatc["albedo"] / math.pi * amb_t.view(3, 1, 1)  # the ambient irradiance is carried by the fill light
        coax_d, coax_s = render.shade_params(flatc, cam.view(3, 1, 1), None, torch.ones(1, 1, 1, device=dev), col_t,
                                             torch.zeros(3, 1, 1, device=dev), torch.tensor([[lcfg.radius]], device=dev), True)

        def lum(x):
            return sensor_mod.luminance(x).reshape(-1)

        vert = torch.where(hit, self.faces[gb["face"].clamp(min=0), gb["bary"].argmax(0)], self.n).reshape(-1)  # n = sentinel
        others = [l.position for l in credit if l.kind == "point" and l.intensity > 0]
        if others:  # a patch that the coaxial or the tilted light sees in its specular configuration is not a target again
            in_lobe = render.lobe_masks(gb, torch.tensor(others, dtype=torch.float32, device=dev).t(), lcfg.radius).any(0).reshape(-1) & hit.reshape(-1)
            seen = in_lobe.nonzero().squeeze(1)
            self.observed.index_add_(0, vert[seen], torch.ones(seen.shape[0], device=dev))
        # Pixels the coaxial light already highlights are not worth a target.  Where its lobe is resolved, the
        # pixel-centre value tells; where the lobe is narrower than a pixel, the centre can miss it while the pixel
        # carries it (the same aliasing the renderer averages over), so there the renderer's upper bound of the
        # specular anywhere in the pixel decides.
        dif0 = d_amb + inten * coax_d  # (3, 1, N): the frame under the main light alone
        already = coax_s.amax(0)[0] * inten / dif0.amax(0)[0].clamp(min=1e-12)  # coaxial specular / diffuse
        coax_set = render.LightSet([light.Light("L5", "point", cam.tolist(), (0, 0, 0), inten, col.tolist(), (0, 0, 0), lcfg.radius)], dev)
        change = sum(render._neighbour_delta(gb[key], hit, gb["depth"]).clamp(min=0) for key in ("normal", "view"))
        unresolved = render.under_resolved(gb, coax_set, change, dif0.reshape(3, h, w), self.cfg.occupied, render.SPARSE_KAPPA).reshape(-1)
        nv = (gb["normal"] * gb["view"]).sum(0)
        mask = (hit & (gb["bary"].amax(0) >= 0.5) & (nv >= math.cos(math.radians(self.cfg.max_incidence_deg)))).reshape(-1)
        cand = torch.nonzero(mask & (already <= self.cfg.occupied) & ~unresolved).squeeze(1)
        if cand.shape[0] == 0:
            # nothing left to aim at (the object is a speck at the far end of some orbits): the fill light alone, so
            # that the frame is still lit like the frame under the main light instead of being empty
            if not bool(on.any()):
                return []
            amb_lum, coax_lum = lum(d_amb), lum(coax_d)
            fill = ((lum(d_amb + inten * coax_d) - amb_lum) / coax_lum.clamp(min=1e-9))[on].median().clamp(min=0)
            return [light.Light("L5", "point", cam.tolist(), (0, 0, 0), float(fill), col.tolist(), amb.tolist(), lcfg.radius)]
        cand = cand[torch.randperm(cand.shape[0], generator=self.rng, device=dev)]  # ties fall at random, not in raster order
        pool = cand[self.observed[vert[cand]].argsort()[: self.cfg.pool * self.cfg.per_frame]]  # least observed first
        k = min(self.cfg.per_frame, pool.shape[0])
        py, px = (pool // w).cpu().numpy(), (pool % w).cpu().numpy()
        close = (np.abs(py[:, None] - py[None]) < self.cfg.separation) & (np.abs(px[:, None] - px[None]) < self.cfg.separation)  # closer than the separation, in the image
        pick = farthest_points(gb["pos"].reshape(3, -1)[:, pool].t().cpu().numpy(), k, close)  # spread apart on the surface, never side by side in the image
        targets = pool[pick]  # flattened pixel indices
        k = targets.shape[0]  # fewer than per_frame when the candidates lie close together
        flat = gb["pos"].reshape(3, -1)
        p, n, v = flat[:, targets], gb["normal"].reshape(3, -1)[:, targets], gb["view"].reshape(3, -1)[:, targets]
        mirror = 2 * (n * v).sum(0) * n - v
        dist = (cam[:, None] - p).norm(dim=0)
        flashes = p + dist * F.normalize(mirror, dim=0)  # (3, k)
        radius_all = torch.tensor([lcfg.radius] + [self.cfg.radius] * k, device=dev)
        first_amb = torch.zeros(3, k + 1, 1, device=dev)
        first_amb[:, 0, 0] = amb_t

        # The targets as the camera sees them: the ss x ss samples of each target pixel.  All lights are shaded against
        # all samples in one call (light x sample maps, (3, L, N)), with no host round trip until the end.
        ss = render.SS
        sub = render.sample_blocks(fine, w, ss, targets)
        hit_s = sub["hit"].reshape(1, 1, k, ss * ss).float()
        n_s = hit_s.sum(-1).clamp(min=1)  # (1, 1, k, 1)

        def per_target(x):  # (3, N) or (3, L, N) sample maps -> (3, k) or (3, L, k): each target's footprint mean
            stacked = x.ndim == 3
            x = x.reshape(3, x.shape[1], k, ss * ss) if stacked else x.reshape(3, 1, k, ss * ss)
            out = (x * hit_s).sum(-1) / n_s
            return out if stacked else out.squeeze(1)

        def shade_all(positions, intensity, ambient, radius):  # every light at every target sample
            return render.shade_params(sub, positions[:, :, None], None, intensity.view(1, -1, 1), col_t, ambient, radius.view(1, -1, 1), True)

        def flash_power(wanted):  # the wanted intensities, each within its bounds; the largest are lowered to fit the budget
            return water_fill(wanted.clamp(1e-6 * inten, self.cfg.max_intensity * inten), self.cfg.budget * inten)

        d_own, s_own = shade_all(flashes, torch.ones(k, device=dev), torch.zeros(3, k, 1, device=dev), torch.full((k,), self.cfg.radius, device=dev))
        d1_c = torch.einsum("cii->ci", per_target(d_own))  # (3, k) the own flash's diffuse radiance at its target, per unit intensity
        eye = torch.eye(k, device=dev)[None, :, :, None]
        s1_c = (s_own.reshape(3, k, k, ss * ss) * eye * hit_s).sum((1, 3)) / n_s.reshape(k)  # (3, k) specular per unit intensity, own light
        s1 = s1_c.amax(0)
        positions_all = torch.cat([cam.view(3, 1), flashes], 1)

        flash_d, flash_s = render.shade_params(flatc, flashes[:, :, None], None, torch.ones(1, k, 1, device=dev), col_t,
                                               torch.zeros(3, k, 1, device=dev), torch.full((1, k, 1), self.cfg.radius, device=dev), True)
        unit_d, unit_s = torch.cat([coax_d, flash_d], 1), torch.cat([coax_s, flash_s], 1)  # (3, L, N), the fill first

        def frame_maps(weight):  # (3, h, w) diffuse and specular of the frame for light intensities `weight` (k + 1,)
            scale = weight.view(1, k + 1, 1)
            return ((unit_d * scale).sum(1, keepdim=True) + d_amb).reshape(3, h, w), (unit_s * scale).sum(1).reshape(3, h, w)

        coax = coax_d  # the fill light's diffuse at unit intensity
        m0 = lum(d_amb + inten * coax)[on].median()  # the frame under the main light alone: its median luminance
        b = lum(coax)  # how much the fill raises the luminance of each pixel, per unit intensity

        def fill_power(intensity):
            """The fill that gives the frame, flashes included, the median luminance of the frame under the main light
            alone: with luminance a + fill b, the median of (m0 - a) / b over the pixels leaves half of them at m0."""
            a = lum((unit_d[:, 1:] * intensity.view(1, k, 1)).sum(1, keepdim=True) + d_amb)
            return ((m0 - a) / b.clamp(min=1e-9))[on].median().clamp(min=0)

        e = lum(d_amb)  # the luminance of the ambient alone, per pixel
        flash_lum = sensor_mod.luminance(unit_d[:, 1:]).reshape(k, -1)  # each flash's diffuse luminance at unit intensity

        def within_brightness(intensity):
            """Lower the brightest flashes of a frame to a common level until the median luminance of the frame (ambient
            and flashes; the fill can only add) is at most `brightest` times that of the frame under the main light
            alone.  A flash close to a fold lights it far more than the main light does; without this bound such frames
            are exposed several times darker than the L0 ones, with a few hot pools.  The faint flashes of smooth
            targets, which add nothing to the brightness, are left alone."""
            lo, hi = torch.zeros((), device=dev), intensity.amax().clamp(min=1e-12)
            for _ in range(12):  # bisection on the device, no host round trip
                mid = (lo + hi) / 2
                over = ((flash_lum * torch.minimum(intensity, mid).view(k, 1)).sum(0) + e)[on].median() > self.cfg.brightest * m0
                lo, hi = torch.where(over, lo, mid), torch.where(over, mid, hi)
            return torch.minimum(intensity, lo)

        wanted = self.cfg.ratio * per_target(sub["albedo"].reshape(3, -1) / math.pi * amb_t.view(3, 1)).amax(0) / s1.clamp(min=1e-12)  # ambient only
        intensity = within_brightness(flash_power(wanted))
        fill = fill_power(intensity)
        maps = shown = None
        off_diagonal = ~torch.eye(k, dtype=torch.bool, device=dev)
        for rnd in range(self.cfg.rounds + 5):  # re-balance against what the targets' pixels carry and the forecast exposure
            dif, spe = shade_all(positions_all, torch.cat([fill.view(1), intensity]), first_amb, radius_all)
            dif_t, spe = per_target(dif), per_target(spe)  # (3, L, k): every light's diffuse and specular at every target
            total = dif_t.sum(1)  # (3, k) the targets' diffuse radiance
            wanted = self.cfg.ratio * total.amax(0) / s1.clamp(min=1e-12)  # the intensity that raises the aimed ratio
            if sensor is not None:
                dif_f, spe_f = frame_maps(torch.cat([fill.view(1), intensity]))
                maps = (dif_f + spe_f, dif_f)  # what the camera sees, and its specular-free part
                s = sensor.predict(*maps, hit)
                gain = sensor.gain.view(3, 1)
                # what the pixel carries without its own flash: the diffuse of the other lights, and the specular of
                # the fill and the other flashes (the lobes of neighbouring targets overlap on rough patches)
                present = (total - intensity[None] * d1_c) + (spe.sum(1) - intensity[None] * s1_c)
                exposed = present * (gain * s)  # after white balance and exposure
                # The flash adds its highlight and, on a rough patch, as much diffuse again.  Each channel's share of
                # that scales like its diffuse, and the highlight is white where the tissue is red: every channel must
                # keep its share of the range that the exposure leaves above what is already there.
                allowed = (self.cfg.headroom * (self.cfg.ceiling - exposed).clamp(min=0) / ((s1_c + d1_c) * gain * s).clamp(min=1e-12)).amin(0)  # the largest such intensity
                # What each flash adds at every other target, per unit intensity (its highlight there, and its diffuse
                # on a rough patch): a flash may pour at most the rest of the range that another target's pixel leaves
                # free into it.  Without this, the broad lobe of a rough target saturates a neighbouring target's pixel,
                # and that target's own flash, which may add nothing above the ceiling, is switched off.
                unit = (dif_t[:, 1:] + spe[:, 1:]) / intensity.clamp(min=1e-30)[None, :, None]  # (3, k, k): flash i at target t
                pours = unit * (intensity[None, :, None] * gain[:, :, None] * s)  # (3, k, k), exposed units, as lit now
                free = (self.cfg.ceiling - exposed[:, None, :] + pours).clamp(min=0)  # the range at t above what it carries without flash i
                cross_pair = torch.where(off_diagonal[None] & (unit > 0), (1 - self.cfg.headroom) * free / (unit * (gain[:, :, None] * s)).clamp(min=1e-30),
                                         torch.full_like(free, float("inf")))  # (3, k, k)
                cross = cross_pair.amin((0, 2))  # (k,)
                pour_into = torch.where(torch.isfinite(cross), cross_pair.permute(1, 0, 2).reshape(k, -1).argmin(1) % k, torch.full_like(cross, -1))  # the tightest target
                shown = dict(exposed=exposed, fill=spe[:, 0], flashes=spe[:, 1:].sum(1) - intensity[None] * s1_c, allowed=allowed, cross=cross, pour_into=pour_into, bound=wanted)
                wanted = torch.minimum(torch.minimum(wanted, allowed), cross)
            # The four rounds after the re-balancing only lower: every flash adds radiance to the other targets, so
            # raising one can break the bound of another while the intensities still move; once the final lights are in
            # place, lowering breaks nothing.  Lowering flashes also raises the fill (the median is matched again),
            # which adds to every target, hence more than one pass.  The last iteration only evaluates, for `self.last`.
            if rnd < self.cfg.rounds:
                intensity = within_brightness(flash_power(wanted))
            elif rnd < self.cfg.rounds + 4:
                intensity = within_brightness(torch.minimum(intensity, wanted))
            if rnd < self.cfg.rounds + 4:
                fill = fill_power(intensity)
        # what the returned lights were planned against (kept for diagnostics)
        self.last = dict(targets=targets, exposure=None if sensor is None else s, diffuse=total, specular=spe.sum(1), own=s1_c, own_diffuse=d1_c, intensity=intensity, frame=maps,
                         shown=shown)
        pos_list, values, fill_value = flashes.t().tolist(), intensity.tolist(), float(fill)  # the only device-to-host copies
        zero = (0, 0, 0)
        lights = [light.Light("L5", "point", cam.tolist(), zero, fill_value, col.tolist(), amb.tolist(), lcfg.radius)]
        lights += [light.Light("L5", "point", pos_list[i], zero, values[i], col.tolist(), zero, self.cfg.radius) for i in range(k)]
        # bookkeeping: the pixels that are now inside a lobe of a flash that raised a measurable highlight, credited to
        # their dominant vertex
        measured = intensity * s1 >= self.cfg.min_ratio * total.amax(0).clamp(min=1e-12)
        in_lobe = (render.lobe_masks(gb, flashes, self.cfg.radius) & measured[:, None, None]).any(0).reshape(-1)
        seen = (mask & in_lobe).nonzero().squeeze(1)
        self.observed.index_add_(0, vert[seen], torch.ones(seen.shape[0], device=dev))
        return lights
