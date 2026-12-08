"""nvdiffrast G-buffer pass and analytic Cook-Torrance GGX shading.

The shading is the same model as mvbrdf_shr/world/renderer.py (Schlick Fresnel, GGX with alpha = roughness^2,
Schlick-GGX visibility, F0 = 0.04 * specular_weight when metalness = 0), evaluated per pixel from the G-buffer.
Three additions for physical plausibility:

- the light source has an angular size, so the specular lobe is widened: alpha^2 = roughness^4 + (radius / distance)^2
  (a prefiltered extended source, as for environment maps), with roughness floored at MIN_ROUGHNESS;
- the GGX normal distribution has no epsilon in its denominator: the project's version adds 1e-6, which caps the
  specular peak of smooth materials (roughness below 0.15);
- a pixel integrates the radiance over its footprint: the specular lobe is averaged over SS x SS samples of the
  pixel.  At endoscope distances the lobes of smooth materials are a fraction of a pixel wide; shading only the
  pixel centre aliases them by an order of magnitude (selftest.py and mitsuba_check.py quantify it).

Normals are two-sided (flipped towards the camera), and back faces are rasterised, so the same code renders solids
from outside and a lumen wall from inside.

Rasterisation uses a vertex soup (three corners per triangle) so that exact barycentrics come out of the same
interpolation as the vertex attributes.  Buffer indices in this module: bary 0:3, normal 3:6, albedo 6:9,
roughness 9:10, specular 10:11, metalness 11:12, camera-space depth 12:13.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import boot

_PI, _EPS = 3.141592653589793, 1e-6
NEAR, FAR = 0.05, 400.0
MIN_ROUGHNESS = 0.05
SS = 7  # shading samples per pixel and axis; odd, so that the pixel centre is one of them
SPARSE_THRESHOLD = 1e-3  # a specular lobe below this fraction of the pixel's diffuse is shaded at the pixel centre only
SPARSE_KAPPA = 0.05  # ... and so is one whose relative change inside the pixel is below this
SHADING_KEYS = ("pos", "normal", "view", "albedo", "roughness", "specular", "metalness")


def _schlick(cos, f0):
    return f0 + (1 - f0) * (1 - cos).clamp(0, 1).pow(5)


def analyser_factor(cos_i, specular, polar):
    """v2 polarisation: the specular reflection of unpolarised light at a dielectric, behind a linear polariser that passes
    one Fresnel component - r_s (perpendicular to the plane of incidence; 's': strong at grazing incidence, the highlights
    grow) or r_p (parallel; 'p': zero at Brewster's angle, the highlights shrink) - relative to the unanalysed whole
    (r_s + r_p) / 2.  So the analysed specular is 2 r_s / (r_s + r_p) times the unanalysed one ('s': between 1 and 2) or
    2 r_p / (r_s + r_p) ('p': between 0 and 1).  Both are 1 at normal incidence, where the specular reflection is
    unpolarised - the centre of a coaxial highlight is never suppressed.  `cos_i` (1, a, b) is the cosine of the
    incidence angle at the microfacet (n.h = h.v); the refractive index is the one behind the material's F0 = 0.04 *
    specular.  Schlick's term of the shading model approximates (r_s + r_p) / 2, so the analysed component is the
    model's specular times this factor."""
    n = (1 + (0.04 * specular.clamp(min=1e-6, max=0.99)).sqrt()) / (1 - (0.04 * specular.clamp(min=1e-6, max=0.99)).sqrt()).clamp(min=1e-6)
    c = cos_i.clamp(1e-4, 1.0)
    g = (n * n - 1 + c * c).clamp(min=1e-8).sqrt()
    r_s, r_p = ((c - g) / (c + g)).square(), ((n * n * c - g) / (n * n * c + g)).square()
    return 2 * (r_s if polar == "s" else r_p) / (r_s + r_p).clamp(min=1e-12)


def analyser_map(gb, light, polar):
    """The analyser factor at the pixel centres of a G-buffer for one light -> (1, h, w)."""
    position, direction, intensity, color, ambient, radius, point = LightSet([light], gb["pos"].device)[0]
    l, att, rho = _light_geometry(gb, position, direction, radius, point)
    half = F.normalize(l + gb["view"], dim=0)
    return analyser_factor((half * gb["view"]).sum(0, keepdim=True), gb["specular"], polar)


def _ggx_d(ndh, a2):
    """GGX normal distribution.  The denominator is the same polynomial as ndh^2 (a2 - 1) + 1, written as
    a2 + (1 - ndh^2) (1 - a2) so that nothing cancels at the peak and no constant is needed: a constant there caps
    D(1) = 1 / (pi a2), i.e. it dims the highlights of smooth materials (the project's renderer adds 1e-6, which
    matters below roughness 0.15)."""
    ndh = ndh.clamp(0, 1)
    a2 = a2.clamp(min=1e-20)
    return a2 / (_PI * (a2 + (1 - ndh.square()) * (1 - a2)).square())


def _smith(c, a):
    k = (a + 1).square() / 8
    return c / (c * (1 - k) + k + _EPS)


def project(verts, c2w, K, w, h):
    """World -> clip space (V, 4).  nvdiffrast puts row 0 of the raster at clip y = -1, so image y (down) maps straight
    onto the row index and no flip is needed."""
    p = (verts - c2w[:3, 3]) @ c2w[:3, :3]
    x, y, z = p.unbind(1)
    return torch.stack(
        [
            (2 * K[0, 0] / w) * x + ((2 * K[0, 2] - w) / w) * z,
            (2 * K[1, 1] / h) * y + ((2 * K[1, 2] - h) / h) * z,
            ((FAR + NEAR) / (FAR - NEAR)) * z - 2 * FAR * NEAR / (FAR - NEAR),
            z,
        ],
        1,
    )


class LightSet:
    """The parameters of a list of lights on the device, uploaded in one copy; indexing gives one light's views.
    (Uploading them light by light costs a host-to-device copy per scalar, which dominates a frame.)
    `batch` gives the same stacked along a new axis, (C, n, 1), for shading all lights in one call against a
    (C, 1, N) point bundle."""

    def __init__(self, lights, device):
        self.n = len(lights)

        def col(attr, shape):
            return torch.tensor([getattr(l, attr) for l in lights], dtype=torch.float32, device=device).view(*shape)

        self.position, self.direction = col("position", (self.n, 3, 1, 1)), col("direction", (self.n, 3, 1, 1))
        self.intensity, self.radius = col("intensity", (self.n, 1, 1)), col("radius", (self.n, 1, 1))
        self.color, self.ambient = col("color", (self.n, 3, 1, 1)), col("ambient", (self.n, 3, 1, 1))
        self.point = [l.kind == "point" for l in lights]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.position[i], self.direction[i], self.intensity[i], self.color[i], self.ambient[i], self.radius[i], self.point[i]

    def batch(self):
        """(position, direction, intensity, color, ambient, radius) with shapes (3, n, 1), (3, n, 1), (1, n, 1), ..."""
        return (self.position.reshape(self.n, 3).t()[:, :, None], self.direction.reshape(self.n, 3).t()[:, :, None], self.intensity.reshape(1, self.n, 1),
                self.color.reshape(self.n, 3).t()[:, :, None], self.ambient.reshape(self.n, 3).t()[:, :, None], self.radius.reshape(1, self.n, 1))


def _light_geometry(gb, position, direction, radius, point):
    """Unit direction to the light, its attenuation and its angular radius, per sample.  The light parameters are
    (C, 1, 1) for one light or (C, n, 1) for n lights against an (C, 1, N) bundle."""
    if not point:
        return direction.view(3, 1, 1).expand(gb["pos"].shape), torch.ones((1, *gb["pos"].shape[1:]), device=gb["pos"].device), torch.zeros((1, 1, 1), device=gb["pos"].device)
    lv = position - gb["pos"]
    dist2 = lv.square().sum(0, keepdim=True).clamp(min=1e-4)
    return lv / dist2.sqrt(), 1 / dist2, radius / dist2.sqrt()


def shade_params(gb, position, direction, intensity, color, ambient, radius, point, polar=None):
    """Diffuse and specular radiance at every sample of a (C, a, b) G-buffer (or point bundle); the ambient irradiance
    belongs to the light.  The light parameters broadcast: (C, 1, 1) for one light, (C, n, 1) for n lights against
    an (C, 1, N) bundle.  With `polar` ('s' or 'p', one light) the light passes a linear polariser on its way in: the
    specular is the Fresnel component the polariser lets through (`analyser_factor`); the diffuse reflection does not
    keep the polarisation and is unchanged."""
    n, v = gb["normal"], gb["view"]
    l, att, rho = _light_geometry(gb, position, direction, radius, point)
    ndl = (n * l).sum(0, keepdim=True).clamp(min=0)
    ndv = (n * v).sum(0, keepdim=True).clamp(min=1e-4)
    direct = color * intensity * att * ndl
    diffuse = gb["albedo"] / _PI * (ambient + direct)
    half = F.normalize(l + v, dim=0)
    ndh = (n * half).sum(0, keepdim=True).clamp(min=0)
    hdv = (half * v).sum(0, keepdim=True).clamp(min=0)
    a2 = (gb["roughness"].square().square() + rho.square()).clamp(min=MIN_ROUGHNESS**4)
    a = a2.sqrt()
    g = _smith(ndl, a) * _smith(ndv, a)
    f0 = 0.04 * (1 - gb["metalness"]) + gb["albedo"] * gb["metalness"]
    spec = gb["specular"] * _ggx_d(ndh, a2) * g * _schlick(hdv, f0) / (4 * ndl * ndv + _EPS) * direct
    if polar:
        spec = spec * analyser_factor(hdv, gb["specular"], polar)
    keep = gb["hit"][None].float()
    return diffuse * keep, spec * keep


def shade(gb, light, polar=None):
    """shade_params for one Light object."""
    return shade_params(gb, *LightSet([light], gb["pos"].device)[0], polar=polar)


BATCH_LIMIT = 8_000_000  # samples x lights: above this the stacked form needs too much memory and the lights are looped


def shade_set(gb, lights, batched=None, polar=None):
    """Diffuse and specular of a light set, summed over the lights - in one call when the set is small enough
    (`LightSet.batch`), light by light otherwise."""
    ls = lights if isinstance(lights, LightSet) else LightSet(lights, gb["pos"].device)
    shape = gb["pos"].shape
    if batched is None:
        batched = ls.n > 1 and all(ls.point) and shape[1] * shape[2] * ls.n <= BATCH_LIMIT
    if batched:
        flat = {key: gb[key].reshape(gb[key].shape[0], 1, -1) for key in SHADING_KEYS}
        flat["hit"] = gb["hit"].reshape(1, -1)
        d, s = shade_params(flat, *ls.batch(), True, polar=polar)
        return d.sum(1, keepdim=True).reshape(3, *shape[1:]), s.sum(1, keepdim=True).reshape(3, *shape[1:])
    diffuse, spec = torch.zeros_like(gb["albedo"]), torch.zeros_like(gb["albedo"])
    for i in range(ls.n):
        d, s = shade_params(gb, *ls[i], polar=polar)
        diffuse, spec = diffuse + d, spec + s
    return diffuse, spec


def _neighbour_delta(a, hit, depth):
    """Per sample, the largest L1 difference of the map `a` between it and its next sample along each axis, when both
    hit the same surface (depth within 5 %); -1 where there is no such neighbour."""
    out = []
    for dim in (1, 2):  # axis of a (C, h, w) map; `hit` is 2-D, so the same axis is one lower there

        def cut(t, dim=dim):
            ax = dim - (t.ndim == 2)
            return t.narrow(ax, 1, t.shape[ax] - 1), t.narrow(ax, 0, t.shape[ax] - 1)

        b, c = cut(a)
        hb, hc = cut(hit)
        db, dc = cut(depth)
        ok = hb & hc & ((db - dc).abs() < 0.05 * dc)[0]
        d = torch.where(ok[None], (b - c).abs().sum(0, keepdim=True), torch.full_like(b[:1], -1.0))  # between consecutive samples
        pad = torch.full_like(d.narrow(dim, 0, 1), -1.0)
        out.append(torch.maximum(torch.cat([d, pad], dim), torch.cat([pad, d], dim)))  # to the next / to the previous sample
    return torch.maximum(out[0], out[1])


def under_resolved(gb, ls, change, diffuse, threshold=SPARSE_THRESHOLD, kappa=SPARSE_KAPPA):
    """Pixels in which the specular lobe of some light is both significant and under-resolved by the pixel grid, i.e.
    where it changes appreciably inside the pixel footprint (1) an upper bound of the specular anywhere in the pixel
    exceeds `threshold` times the pixel's diffuse radiance and (2) the change of 1 - n.h across one pixel exceeds
    `kappa` times the lobe's own scale, a2 + (1 - n.h) at the centre, which bounds the relative change of the normal
    distribution inside the pixel.  The bound takes the centre dot products moved by the largest neighbour-to-neighbour
    change of the normal, view and light directions, with Smith and Fresnel set to 1.  -> bool (h, w)"""
    n, v = gb["normal"], gb["view"]
    hit, depth = gb["hit"], gb["depth"]
    ndv = (n * v).sum(0, keepdim=True)
    out = torch.zeros_like(hit)
    for i in range(ls.n):
        position, direction, intensity, color, ambient, radius, point = ls[i]
        l, att, rho = _light_geometry(gb, position, direction, radius, point)
        du = change + _neighbour_delta(l, hit, depth).clamp(min=0)  # an upper bound of the change of n.h per pixel
        u = 1 - (n * F.normalize(l + v, dim=0)).sum(0, keepdim=True)  # 1 - n.h at the centre
        ndl = (n * l).sum(0, keepdim=True)
        a2 = (gb["roughness"].square().square() + rho.square()).clamp(min=MIN_ROUGHNESS**4)
        lo = (ndl - du).clamp(min=1e-3) * (ndv - du).clamp(min=1e-3)
        bound = gb["specular"] * _ggx_d(1 - (u - du).clamp(min=0), a2) / (4 * lo) * color * intensity * (1.1 * att) * (ndl + du).clamp(0, 1)
        significant = bound.amax(0, keepdim=True) > threshold * diffuse.amax(0, keepdim=True).clamp(min=1e-12)
        out = out | (significant & (du > kappa * (a2 + u)))
    return out


def block_mean(x, hit, ss):
    """Mean over the samples of each block that hit the surface, for the bundles of `sample_blocks` -> (C, P)."""
    x, hit = x.reshape(x.shape[0], -1, ss * ss), hit.reshape(-1, ss * ss)
    return (x * hit).sum(-1) / hit.sum(-1).clamp(min=1)


def sample_blocks(fine, w, ss, blocks):
    """The ss x ss fine-grid samples of the G-buffer at coarse pixel indices `blocks` (flattened), as a point bundle
    (C, 1, P * ss * ss) that `shade` accepts - the samples of a block are consecutive - plus their hit flags."""
    ar = torch.arange(ss, device=blocks.device)
    rows = ((blocks // w)[:, None, None] * ss + ar[None, :, None]).expand(-1, ss, ss).reshape(-1)
    cols = ((blocks % w)[:, None, None] * ss + ar[None, None, :]).expand(-1, ss, ss).reshape(-1)
    out = {key: fine[key][:, rows, cols].reshape(-1, 1, len(rows)) for key in SHADING_KEYS}
    out["hit"] = fine["hit"][rows, cols].reshape(1, -1)
    return out


def footprint_pixels(gb, lights, threshold=SPARSE_THRESHOLD, kappa=SPARSE_KAPPA, diffuse_change=0.01):
    """The pixels whose stored shading (`shade_image`) is averaged over their footprint and is therefore not
    described by their centre sample alone: those where a specular lobe is significant and under-resolved, those
    where the diffuse radiance changes by more than `diffuse_change` of itself between neighbours (creases, where
    n.l varies fast across a pixel), those without a same-surface neighbour (silhouettes), and one pixel around
    them -> bool (h, w)."""
    ls = lights if isinstance(lights, LightSet) else LightSet(lights, gb["pos"].device)
    hit, depth = gb["hit"], gb["depth"]
    dn, dv = _neighbour_delta(gb["normal"], hit, depth), _neighbour_delta(gb["view"], hit, depth)
    diffuse, _ = shade_set(gb, ls)
    dl = _neighbour_delta(diffuse.sum(0, keepdim=True), hit, depth)  # the diffuse radiance summed over the channels
    cand = under_resolved(gb, ls, dn.clamp(min=0) + dv.clamp(min=0), diffuse, threshold, kappa) | (dn < 0) | (dv < 0)
    cand |= dl > diffuse_change * diffuse.sum(0, keepdim=True).clamp(min=1e-12)
    return F.max_pool2d((cand & hit)[None].float(), 3, 1, 1)[0, 0] > 0


class MeshRenderer:
    def __init__(self, scene, device, mem_fraction=0.12):
        self.dr = boot.raster()
        torch.cuda.set_per_process_memory_fraction(mem_fraction, 0)
        self.ctx = self.dr.RasterizeCudaContext()
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)  # noqa: E731
        self.verts = t(scene.verts)
        self.faces = t(scene.faces).long()  # (F, 3); nvdiffrast rasterises back faces too, the nearest surface wins
        self.n_faces = int(scene.face_id.shape[0])
        self.face_id = t(scene.face_id).long()
        self.attr = torch.cat([t(scene.normals), t(scene.albedo), t(scene.roughness), t(scene.specular), t(scene.metalness)], 1)
        self.device = device
        n = self.faces.shape[0] * 3
        self.tri = torch.arange(n, dtype=torch.int32, device=device).view(-1, 3)
        self.bary = torch.eye(3, device=device).repeat(self.faces.shape[0], 1)  # corner -> unit vector

    def gbuffer(self, c2w, K, w, h):
        """Per-pixel surface data. Float maps are (C, h, w); face is -1 in the background."""
        clip = project(self.verts, c2w, K, w, h)
        soup = clip[self.faces].reshape(-1, 4)
        attr = torch.cat([self.bary, self.attr[self.faces].reshape(-1, self.attr.shape[1]), soup[:, 3:4]], 1)
        rast, _ = self.dr.rasterize(self.ctx, soup[None], self.tri, [h, w])
        face = rast[0, ..., 3].long() - 1
        hit = face >= 0
        out, _ = self.dr.interpolate(attr[None], rast, self.tri)
        out = out[0].permute(2, 0, 1)  # (C, h, w)
        v, xs = torch.arange(h, device=self.device) + 0.5, torch.arange(w, device=self.device) + 0.5
        yy, xx = torch.meshgrid(v, xs, indexing="ij")
        depth = out[12:13]
        ray = torch.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], torch.ones_like(xx)])
        pos = (ray * depth).permute(1, 2, 0) @ c2w[:3, :3].T + c2w[:3, 3]
        pos = pos.permute(2, 0, 1)
        view = F.normalize(c2w[:3, 3].view(3, 1, 1) - pos, dim=0)
        normal = F.normalize(out[3:6], dim=0)
        normal = normal * torch.sign((normal * view).sum(0, keepdim=True))
        gb = dict(
            bary=out[0:3],
            normal=normal,
            albedo=out[6:9],
            roughness=out[9:10],
            specular=out[10:11],
            metalness=out[11:12],
            depth=depth,
            pos=pos,
            view=view,
            face=face,
            hit=hit,
            object_id=torch.where(hit, self.face_id[face.clamp(min=0) % self.n_faces], 0),
        )
        return gb

    shade = staticmethod(shade)

    def frame(self, c2w, K, w, h, ss=SS):
        """The G-buffer of an (h, w) image (pixel centres) and the ss x ss finer one it is cut out of, from one
        rasterisation.  The intrinsics keep the pixel-centre convention on the fine grid when scaled by ss, so the
        coarse pixels are exactly the centre samples of the fine grid and the two never disagree."""
        fine = self.gbuffer(c2w, K * ss, w * ss, h * ss)

        def pick(t):  # (C, ss h, ss w) -> (C, h, w); 2-D maps likewise
            return t.reshape(t.shape[0], h, ss, w, ss)[:, :, ss // 2, :, ss // 2] if t.ndim == 3 else t.reshape(h, ss, w, ss)[:, ss // 2, :, ss // 2]

        return {key: pick(val) for key, val in fine.items()}, fine

    def footprint(self, fine, diffuse, spec, ss=SS):
        """Average ss x ss samples of a fine G-buffer image into (3, h, w) pixels, over the samples that hit the
        surface.  A pixel is kept when its centre sample hits (as in the coarse G-buffer), so silhouettes are not
        darkened."""
        h, w = fine["hit"].shape
        n = fine["hit"].float().reshape(h // ss, ss, w // ss, ss).sum((1, 3))[None].clamp(min=1)
        centre = fine["hit"].reshape(h // ss, ss, w // ss, ss)[:, ss // 2, :, ss // 2]
        return tuple(x.reshape(3, h // ss, ss, w // ss, ss).sum((2, 4)) / n * centre[None].float() for x in (diffuse, spec))

    def shade_full(self, fine, lights, ss=SS, polar=None, tiles=1):
        """Reference: every pixel's diffuse and specular averaged over its footprint (lights looped: the stacked
        form would not fit at the fine resolution).  With `tiles` > 1 the fine grid is shaded tile by tile (`tiles` x
        `tiles` of them): the same samples, a `tiles^2`th of the memory at a time."""
        if tiles <= 1:
            return self.footprint(fine, *shade_set(fine, lights, batched=False, polar=polar), ss)
        h, w = fine["hit"].shape
        rows = []
        for i in range(tiles):
            row = []
            for j in range(tiles):
                y0, y1, x0, x1 = i * h // tiles, (i + 1) * h // tiles, j * w // tiles, (j + 1) * w // tiles
                sub = {key: fine[key][..., y0:y1, x0:x1] for key in (*SHADING_KEYS, "hit")}
                row.append(self.footprint(sub, *shade_set(sub, lights, batched=False, polar=polar), ss))
            rows.append(row)
        return tuple(torch.cat([torch.cat([tile[c] for tile in row], 2) for row in rows], 1) for c in (0, 1))

    def shade_image(self, fine, coarse, lights, ss=SS, threshold=SPARSE_THRESHOLD, kappa=SPARSE_KAPPA, polar=None):
        """Diffuse and specular images (3, h, w) of a light set, as the dataset stores them.

        The diffuse lobe is smooth inside a pixel, so it is taken at the pixel centre (the coarse G-buffer).  The
        specular lobe is averaged over the ss x ss samples of the pixel footprint where it is significant and
        under-resolved (`under_resolved`); elsewhere its centre value is kept, since it changes by less than `kappa`
        inside the pixel or is below `threshold` times the diffuse anyway.  `shade_full` is the reference.  A pixel
        whose centre sample misses the surface stays empty, as its G-buffer entry says, even when part of its
        footprint hits it.  `polar`: the analyser component of the specular (v2), for a single light."""
        ls = lights if isinstance(lights, LightSet) else LightSet(lights, coarse["pos"].device)
        diffuse, spec = shade_set(coarse, ls, polar=polar)
        cand = footprint_pixels(coarse, ls, threshold, kappa)
        w = coarse["hit"].shape[1]
        idx = (cand & coarse["hit"]).reshape(-1).nonzero().squeeze(1)
        if idx.numel() > 0:
            sub = sample_blocks(fine, w, ss, idx)
            d, s = shade_set(sub, ls, polar=polar)
            diffuse[:, idx // w, idx % w], spec[:, idx // w, idx % w] = block_mean(d, sub["hit"], ss), block_mean(s, sub["hit"], ss)
        return diffuse, spec

    analyser_map = staticmethod(analyser_map)


def lobe_mask(gb, light, factor=0.91, position=None):
    """Pixels whose half vector lies within `factor` x alpha_eff of the normal (the half-maximum width of GGX)."""
    p, v = gb["pos"], gb["view"]
    base = gb["roughness"].square().square()
    if light.kind == "point":
        lv = (torch.tensor(light.position, device=p.device) if position is None else position).view(3, 1, 1) - p
        dist = lv.norm(dim=0, keepdim=True).clamp(min=1e-4)
        l = lv / dist
        a2 = (base + (light.radius / dist).square()).clamp(min=MIN_ROUGHNESS**4)
    else:
        l = torch.tensor(light.direction, device=p.device).view(3, 1, 1).expand_as(p)
        a2 = base.clamp(min=MIN_ROUGHNESS**4)
    ndh = (gb["normal"] * F.normalize(l + v, dim=0)).sum(0)
    return ndh >= torch.cos(factor * a2.sqrt())[0]


def lobe_masks(gb, positions, radius, factor=0.91):
    """lobe_mask for point lights of a common radius at `positions` (3, L), all in one call -> (L, h, w)."""
    p, v = gb["pos"], gb["view"]
    lv = positions[:, :, None, None] - p[:, None]  # (3, L, h, w)
    dist = lv.norm(dim=0, keepdim=True).clamp(min=1e-4)
    a2 = (gb["roughness"].square().square()[:, None] + (radius / dist).square()).clamp(min=MIN_ROUGHNESS**4)
    ndh = (gb["normal"][:, None] * F.normalize(lv / dist + v[:, None], dim=0)).sum(0)
    return ndh >= torch.cos(factor * a2.sqrt())[0]
