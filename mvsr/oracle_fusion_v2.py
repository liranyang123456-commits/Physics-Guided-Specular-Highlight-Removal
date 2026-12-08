"""How much can the other frames give at best, on v2?  The geometry-based oracle of oracle_fusion.py on the three camera
paths, with the light brackets of the station frames as a second kind of source.

For a reference frame (a station frame) every object pixel is projected into the sources with the true depth and poses.
A source pixel is a candidate when the same surface point is visible there, is not clipped and carries little specular
(below the dataset's highlight threshold, 0.04).  The candidate's radiance is transferred to the reference view with the
true irradiance ratio between the two frames' lights (the dataset's own shading formula) and the candidates are
averaged.  Pixels without any candidate keep the input.  Nothing is learned.

Source sets
  view    the coaxial frames at +-1 ... +-64 frames: what a change of viewpoint alone gives (the K = 2, 4, 8, 14 nearest)
  light   the other variants of the reference frame itself (L2r, L5 and the direction and polarisation brackets): what
          a change of light at the same pose gives; also each kind on its own (`only_D10`, `only_D30`, `only_Q`, ...)
  either  both
  any     `view` plus the base lights L2r and L5 at +-1 ... +-64 frames: viewpoint and light both changing
Each with the sources' observed pixels (noisy 8-bit) and with their noise-free ground-truth images.  The candidates of
a pixel are averaged with inverse-variance weights: the sensor's shot and read noise (in the linear signal) and the
8-bit quantisation of both images, propagated through the transfer - a dark source pixel counts for little.

    python -I -u oracle_fusion_v2.py <sequence dir>... [--every 8] [--mem 0.1] [--name pilot]
                                    [--offsets=-28,-16,16,28 --view-k=4]   # other neighbours than +-1 ... +-64: the bound of a given set
                                                                             (the "=" is needed: the value starts with a minus)
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "多视图内窥镜数据集_v2"))
from mvds import io, light, sensor  # noqa: E402
from mvds.reader import Sequence  # noqa: E402

OFFSETS = (1, -1, 2, -2, 4, -4, 8, -8, 16, -16, 32, -32, 64, -64)
VIEW_K = (2, 4, 8, 14)
PIECES = ("view", "light", "either", "any")
THR = 0.04
WORKERS = 6


def srgb_inv(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def srgb_inv_t(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


Q8 = (1 / 255) ** 2 / 12  # variance of the 8-bit quantisation, in display units


def srgb(x):
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp(min=1e-12) ** (1 / 2.4) - 0.055)


def dsrgb(x):
    """The derivative of the sRGB transfer."""
    return torch.where(x <= 0.0031308, torch.full_like(x, 12.92), (1.055 / 2.4) * x.clamp(min=1e-6) ** (1 / 2.4 - 1))


class Frame:
    """One frame of light variant ``v``: linear radiance (observed; noise-free too when asked), specular level, saturation,
    the camera's response; and for a reference frame also the normals, the masks and the stored ground truth.  All the
    variants of a frame share one G-buffer."""

    def __init__(self, seq, vig, k, v, gbuf, device, clean=False, full=False):
        r, g = seq.root, gbuf
        rgb = io.load_png(r / f"rgb/{v}/{k:06d}.png").astype(np.float32) / 255
        gain, expo = seq.gain(v).reshape(1, 1, 3), seq.exposure(k, v)
        cam = (gain * expo * vig[..., None]).astype(np.float32)
        hdr, dif = seq.hdr(k, v), seq.diffuse(k, v)
        t = lambda a: torch.from_numpy(np.array(a, dtype=np.float32, order="C", copy=True)).to(device)  # noqa: E731
        self.lin = t((srgb_inv(rgb) / np.maximum(cam, 1e-6)).transpose(2, 0, 1))  # back to radiance, the camera response undone
        self.rgb, self.cam = t(rgb.transpose(2, 0, 1)), t(cam.transpose(2, 0, 1))
        self.spec = t(((hdr - dif) * gain.reshape(3, 1, 1) * expo).max(0))[None]  # brightest channel after white balance and exposure
        self.sat = t((rgb.max(-1) >= 254.5 / 255).astype(np.float32))[None]
        if clean:
            gt = io.load_png(r / f"gt/{v}/{k:06d}.png").astype(np.float32) / 255
            self.clean, self.gt = t((srgb_inv(gt) / np.maximum(cam, 1e-6)).transpose(2, 0, 1)), t(gt.transpose(2, 0, 1))
        if full:
            self.normal = t(g["normal"].astype(np.float32) / 32767.0)
            self.hl = t((io.load_png(r / f"mask/{v}/{k:06d}.png")[..., 0] > 127).astype(np.float32))[None]
        self.depth = t(g["depth"])
        self.obj = self.depth[0] > 0
        self.c2w = seq.c2w(k).to(device)
        self.lights = [(torch.tensor(l["ambient"], dtype=torch.float32, device=device), torch.tensor(l["color"], dtype=torch.float32, device=device),
                        float(l["intensity"]), torch.tensor(l["position"], dtype=torch.float32, device=device)) for l in seq.light(k, v)]


def irradiance(points, normals, amb, col, inten, pos):
    """E = ambient + colour * intensity * max(0, n.l) / |c - P|^2 for one point light, the dataset's shading
    (mvds.render.shade_params); summed over the lights of a frame (only the first carries the ambient)."""
    l = pos[None] - points
    d2 = l.square().sum(1, keepdim=True).clamp(min=1e-4)
    ndl = (normals * (l / d2.sqrt())).sum(1, keepdim=True).clamp(min=0)
    return amb[None] + col[None] * inten * ndl / d2


class Oracle:
    def __init__(self, seq, device):
        self.seq, self.dev = seq, device
        cfg = sensor.SensorConfig(**seq.meta["sensor"])
        self.shot, self.read = cfg.shot_noise, cfg.read_noise
        self.vig = sensor.Sensor(cfg, seq.meta["light"]["colour"], 0, device).vignette(seq.res[0], seq.res[1], device)[0].cpu().numpy().astype(np.float32)
        self.fx, self.cx, self.fy, self.cy = (float(seq.K[0, 0]), float(seq.K[0, 2]), float(seq.K[1, 1]), float(seq.K[1, 2]))
        self.h, self.w = seq.res
        self.base = [v for v in seq.variants if light.family(v) == "base" and v != "L0"]
        self.brackets = [v for v in seq.variants if light.family(v) in ("direction", "polar")]
        self.groups = {"L2rL5": self.base, "D10": [v for v in self.brackets if v.startswith("D10")], "D30": [v for v in self.brackets if v.startswith("D30")],
                       "Q": [v for v in self.brackets if v.startswith("Q")]}
        self.names = ["input", "naive", "light_observed", "light_clean", *[f"only_{g}_observed" for g in self.groups],
                      *[f"{p}_K{K}_{c}" for p in ("view", "either", "any") for K in VIEW_K for c in ("observed", "clean")]]
        self.acc = {n: dict(err=0.0, hl=0.0, out=0.0, rec=0.0, frames=[]) for n in self.names}
        self.count = dict(obj=0, hl=0, sat=0, **{f"one{o}": 0 for o in OFFSETS})
        self.rows = []

    def frame(self, k, v, gbuf, **kw):
        return Frame(self.seq, self.vig, k, v, gbuf, self.dev, **kw)

    def candidates(self, nb, points, normals, e_ref, resp_ref, ys, xs, same_pose):
        """The source's pixels seen from the reference: for the observed and the noise-free image, the transferred radiance
        (N, 3), whether each is a candidate (visible, unclipped, below the highlight threshold) and its inverse-variance
        weight in reference display units - the sensor's noise (shot, read) and the 8-bit quantisation of both images,
        propagated through the transfer; so a dark source pixel counts for little."""
        if same_pose:
            pick = lambda src: src[:, ys, xs].T  # noqa: E731  the same camera: the pixel itself (C, H, W) -> (N, C)
            pick1 = lambda src: src[0, ys, xs]  # noqa: E731  (1, H, W) -> (N,)
            visible = nb.obj[ys, xs]
        else:
            cam = (points - nb.c2w[:3, 3][None]) @ nb.c2w[:3, :3]  # R^T (P - c)
            z = cam[:, 2].clamp(min=1e-6)
            u, vv = self.fx * cam[:, 0] / z + self.cx, self.fy * cam[:, 1] / z + self.cy
            grid = torch.stack([2 * u / self.w - 1, 2 * vv / self.h - 1], 1).view(1, -1, 1, 2)
            inside = (u >= 1) & (u <= self.w - 2) & (vv >= 1) & (vv <= self.h - 2) & (z > 0)
            sample = lambda src, mode: F.grid_sample(src[None], grid, mode=mode, align_corners=False)[0, :, :, 0]  # noqa: E731  (C, H, W) -> (C, N)
            d_nb = sample(nb.depth, "nearest")[0]
            visible = inside & (d_nb > 0) & ((d_nb - z).abs() < 0.015 * z + 0.004)
            pick = lambda src: sample(src, "bilinear").T  # noqa: E731
            pick1 = lambda src: sample(src, "bilinear")[0]  # noqa: E731
        ok = visible & (pick1(nb.sat) < 0.5) & (pick1(nb.spec) < THR)
        ratio = e_ref / sum(irradiance(points, normals, *lt) for lt in nb.lights).clamp(min=1e-6)
        obs = pick(nb.rgb).clamp(1e-4, 1.0)
        scale = ratio * resp_ref / pick(nb.cam).clamp(min=1e-6)  # source radiance -> reference radiance units

        def cand(src, var_lin):
            """The candidate, `ok`, and its inverse variance in reference display units: the source's noise variance in its
            linear signal (`var_lin`: shot and read noise, zero for the noise-free image) plus the 8-bit step of both images,
            propagated through the transfer and the sRGB curve."""
            var = var_lin + Q8 / dsrgb(obs).square()
            var_y = (dsrgb(srgb(pick(src) * scale)) * scale).square() * var
            return pick(src) * ratio, ok, 1 / var_y.clamp(min=1e-14)

        return cand(nb.lin, srgb_inv_t(obs) * self.shot + self.read**2), cand(nb.clean, torch.zeros_like(obs))

    def fuse(self, cands, fallback):
        """Inverse-variance weighted mean of the candidates; the input where there is none."""
        stack, ok = torch.stack([q[0] for q in cands], 0), torch.stack([q[1] for q in cands], 0)
        w = torch.stack([q[2] for q in cands], 0) * ok[:, :, None]
        has = ok.any(0)
        return torch.where(has[:, None], (stack * w).sum(0) / w.sum(0).clamp(min=1e-30), fallback), has.cpu().numpy()

    def add(self, name, pred, target, is_hl, has, n_obj):
        err = (pred - target).square().cpu().numpy()
        a = self.acc[name]
        a["err"] += float(err.sum()); a["hl"] += float(err[is_hl].sum()); a["out"] += float(err[~is_hl].sum())
        a["rec"] += float(err[is_hl & has].sum())
        a["frames"].append(float(-10 * np.log10(max(err.sum() / (3 * n_obj), 1e-12))))

    def run(self, k):
        seq, dev = self.seq, self.dev
        g = {j: io.load(seq.root / f"gbuf/{j:06d}.nds") for j in (k, *[k + o for o in OFFSETS])}
        ref = self.frame(k, "L0", g[k], clean=True, full=True)
        ys, xs = torch.nonzero(ref.obj, as_tuple=True)
        z_ref = ref.depth[0][ys, xs]
        rays = torch.stack([(xs + 0.5 - self.cx) / self.fx, (ys + 0.5 - self.cy) / self.fy, torch.ones_like(z_ref)], 1)
        points = (rays * z_ref[:, None]) @ ref.c2w[:3, :3].T + ref.c2w[:3, 3][None]  # world surface points
        normals = F.normalize(ref.normal[:, ys, xs].T, dim=1)
        e_ref = sum(irradiance(points, normals, *lt) for lt in ref.lights)
        resp = ref.cam[:, ys, xs].T
        shown = lambda lin: srgb(lin * resp)  # noqa: E731  what the reference camera would show
        target = ref.gt[:, ys, xs].T
        is_hl = (ref.hl[0][ys, xs] > 0.5).cpu().numpy()
        n_obj, n_hl, none = int(ref.obj.sum()), int(is_hl.sum()), np.zeros(int(ref.obj.sum()), bool)
        self.add("input", ref.rgb[:, ys, xs].T, target, is_hl, none, n_obj)
        self.count["obj"] += n_obj; self.count["hl"] += n_hl; self.count["sat"] += int((ref.hl[0][ys, xs] > 0.5)[ref.sat[0][ys, xs] > 0.5].sum())
        with ThreadPoolExecutor(WORKERS) as pool:
            neighbours = {v: {o: pool.submit(self.frame, k + o, v, g[k + o], clean=True) for o in OFFSETS} for v in ("L0", *self.base)}
            same = {v: pool.submit(self.frame, k, v, g[k], clean=True) for v in (*self.base, *self.brackets)}
            view = {"observed": [], "clean": []}
            for o in OFFSETS:
                obs, cln = self.candidates(neighbours["L0"][o].result(), points, normals, e_ref, resp, ys, xs, False)
                view["observed"].append(obs); view["clean"].append(cln)
                self.count[f"one{o}"] += int((is_hl & obs[1].cpu().numpy()).sum())
            light, by = {"observed": [], "clean": []}, {g: [] for g in self.groups}
            for v in (*self.base, *self.brackets):
                obs, cln = self.candidates(same[v].result(), points, normals, e_ref, resp, ys, xs, True)
                light["observed"].append(obs); light["clean"].append(cln)
                by[next(g for g, vs in self.groups.items() if v in vs)].append(obs)
            any_ = {"observed": list(view["observed"]), "clean": list(view["clean"])}
            for v in self.base:
                for o in OFFSETS:
                    obs, cln = self.candidates(neighbours[v][o].result(), points, normals, e_ref, resp, ys, xs, False)
                    any_["observed"].append(obs); any_["clean"].append(cln)
            first = OFFSETS[:2]
            naive = torch.stack([srgb(neighbours["L0"][o].result().lin[:, ys, xs].T * resp) for o in first]).mean(0)  # the nearest neighbours through the reference camera
        fallback = ref.lin[:, ys, xs].T
        self.add("naive", naive, target, is_hl, none, n_obj)
        shares = {}
        for g, cands in by.items():  # one kind of light change at a time
            pred, has = self.fuse(cands, fallback)
            self.add(f"only_{g}_observed", shown(pred), target, is_hl, has, n_obj)
            shares[f"only_{g}"] = float(has[is_hl].mean()) if n_hl else 0.0
        for c in ("observed", "clean"):
            pred, has = self.fuse(light[c], fallback)
            self.add(f"light_{c}", shown(pred), target, is_hl, has, n_obj)
            if c == "observed":
                shares["light"] = float(has[is_hl].mean()) if n_hl else 0.0
            for K in VIEW_K:
                sets = {"view": view[c][:K], "either": view[c][:K] + light[c], "any": view[c][:K] + light[c] + any_[c][len(OFFSETS):]}
                for piece, cands in sets.items():
                    pred, has = self.fuse(cands, fallback)
                    self.add(f"{piece}_K{K}_{c}", shown(pred), target, is_hl, has, n_obj)
                    if c == "observed":
                        shares[f"{piece}{K}"] = float(has[is_hl].mean()) if n_hl else 0.0
        self.rows.append(dict(k=k, dist=seq.distance(k), obj=n_obj, hl=n_hl, input=self.acc["input"]["frames"][-1], naive=self.acc["naive"]["frames"][-1],
                              light_observed=self.acc["light_observed"]["frames"][-1], **{f"{p}_K{VIEW_K[-1]}_observed": self.acc[f"{p}_K{VIEW_K[-1]}_observed"]["frames"][-1] for p in ("view", "either", "any")}, **shares))

    def report(self, seconds):
        db = lambda e, n: 10 * np.log10(max(n, 1) / max(e, 1e-12))  # noqa: E731
        n3, n_out = 3 * self.count["obj"], 3 * (self.count["obj"] - self.count["hl"])
        table = [dict(zip(("method", "psnr_pooled", "psnr_per_frame", "in_highlight", "outside"), (n, db(a["err"], n3), float(np.mean(a["frames"])), db(a["hl"], 3 * self.count["hl"]), db(a["out"], n_out))))
                 for n, a in self.acc.items()]
        return dict(seconds=seconds, count=self.count, table=table,
                    summary={k: {kk: vv for kk, vv in v.items() if kk != "frames"} | {"per_frame_psnr": float(np.mean(v["frames"]))} for k, v in self.acc.items()}, frames=self.rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("roots", nargs="+")
    p.add_argument("--every", type=int, default=8)
    p.add_argument("--mem", type=float, default=0.08)
    p.add_argument("--name", default="pilot")
    p.add_argument("--offsets", default="", help="frame distances of the neighbours, comma separated (default: +-1 ... +-64)")
    p.add_argument("--view-k", default="", help="how many of the nearest neighbours the view sets use (default: 2, 4, 8, 14)")
    a = p.parse_args()
    global OFFSETS, VIEW_K
    OFFSETS = tuple(int(x) for x in a.offsets.split(",")) if a.offsets else OFFSETS
    VIEW_K = tuple(int(x) for x in a.view_k.split(",")) if a.view_k else VIEW_K
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(a.mem, 0)
    torch.set_num_threads(4)
    out, t0 = {}, time.time()
    for root in a.roots:
        seq = Sequence(root)
        far = max(OFFSETS)
        stations = [k for k in range(far, len(seq) - far, a.every) if seq.has(k, "D10a")]
        oracle = Oracle(seq, dev)
        for n, k in enumerate(stations):
            oracle.run(k)
            if (n + 1) % 8 == 0:
                print(f"{seq.root.name}: reference frame {k} ({n + 1}/{len(stations)}), {time.time() - t0:.0f}s", flush=True)
        res = oracle.report(round(time.time() - t0, 1))
        out[seq.root.name] = dict(path=seq.path, mesh=seq.meta["scene"]["kind"], n_frames=len(stations), **res)
        c = res["count"]
        print(f"\n{seq.root.name} ({seq.path}, {seq.meta['scene']['kind']}): {len(stations)} station frames, {c['obj'] / 1e6:.2f} M object pixels, "
              f"{100 * c['hl'] / c['obj']:.2f}% highlight, {100 * c['sat'] / max(c['hl'], 1):.1f}% of the highlight clipped")
        print(f"{'method':<22}{'PSNR pooled':>12}{'per frame':>11}{'in highlight':>14}{'outside':>10}")
        for r in res["table"]:
            print(f"{r['method']:<22}{r['psnr_pooled']:>12.3f}{r['psnr_per_frame']:>11.3f}{r['in_highlight']:>14.3f}{r['outside']:>10.3f}")
        share_keys = ["light", "only_L2rL5", "only_D10", "only_D30", "only_Q", *[f"{p}{K}" for p in ("view", "either", "any") for K in VIEW_K]]
        sh = {key: 100 * float(np.mean([f[key] for f in res["frames"]])) for key in share_keys}
        print("share of the highlight pixels with a candidate, mean over the frames: " + ", ".join(f"{k} {v:.1f}%" for k, v in sh.items()))
        print("  L0 by offset: " + ", ".join(f"{o:+d} {100 * c[f'one{o}'] / max(c['hl'], 1):.1f}%" for o in OFFSETS), flush=True)
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    db = lambda e, n: 10 * np.log10(max(n, 1) / max(e, 1e-12))  # noqa: E731
    for path in sorted({s["path"] for s in out.values()}):  # pooled over the sequences of each camera path
        seqs = [s for s in out.values() if s["path"] == path]
        n3, n_hl = 3 * sum(s["count"]["obj"] for s in seqs), 3 * sum(s["count"]["hl"] for s in seqs)
        nfr = sum(s["n_frames"] for s in seqs)
        print(f"\n=== {path}: pooled over {len(seqs)} sequences ({n3 / 3e6:.2f} M object pixels, {100 * n_hl / n3:.2f}% highlight, {nfr} reference frames)")
        print(f"{'method':<22}{'PSNR pooled':>12}{'per frame':>11}{'in highlight':>14}{'outside':>10}")
        for name in seqs[0]["summary"]:
            err, hl = sum(s["summary"][name]["err"] for s in seqs), sum(s["summary"][name]["hl"] for s in seqs)
            per = sum(s["summary"][name]["per_frame_psnr"] * s["n_frames"] for s in seqs) / nfr
            print(f"{name:<22}{db(err, n3):>12.3f}{per:>11.3f}{db(hl, n_hl):>14.3f}{db(err - hl, n3 - n_hl):>10.3f}")
    (HERE / "results").mkdir(exist_ok=True)
    f = HERE / "results" / f"oracle_fusion_v2_{a.name}.json"
    f.write_text(json.dumps(dict(name=a.name, every=a.every, offsets=OFFSETS, view_k=VIEW_K, threshold=THR, sequences=out), indent=1), encoding="utf-8")
    print("wrote", f)


if __name__ == "__main__":
    main()
