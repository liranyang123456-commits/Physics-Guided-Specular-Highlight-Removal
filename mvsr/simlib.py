"""Access to the produced multi-view simulation dataset (data_v1) for training and evaluation.

The frames are read from a copy on WSL's own disk (``LOCAL``); the generator folder (``DS``) only supplies ``mvds.io``
and ``mvds.sensor``.  Everything here is deterministic given the frame index, so training and evaluation scripts can
share it.

Sample layout for the single-image branch (assembled into SHIQ's by ``sim_batch``): uint8 (7, h, w) [A3 | D3 | T1]
plus a float16 (3, h, w) layer S.
A        simulated camera image (rgb)
D        specular-free image through the same camera (gt)
S        display-space specular layer, noise-free and unclipped: srgb(hdr * camera) - srgb(diffuse * camera), so
         that A = clip(D + S) up to the sensor noise
T        highlight mask of the dataset (linear specular above 0.04 of the display range)

Training crops: the object fills a 512 frame only at the near end of the orbit, and the thin segments never fill a
200 x 200 window.  A crop is therefore taken at one of SIZES (native 200, or 256 / 320 resampled to 200 by area
averaging) wherever at least ``min_obj`` of its area is object.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DS = Path("/mnt/g/Physics-Guided-Specular-Highlight-Removal/05_投稿后延伸/多视图内窥镜数据集_v1")
sys.path.insert(0, str(DS))
from mvds import io, sensor  # noqa: E402

LOCAL = Path("/root/zc_mvds")
INDEX = Path("/root/zc_cache/mvds_index.pt")
SPLITS = ("train", "val", "test")
BLOCK = 8
RES = 512
OUT = 200
SIZES = (200, 256, 320)
SIZE_WEIGHTS = (0.6, 0.25, 0.15)  # native resolution preferred when the object allows it
LIGHT_RADIUS = 0.015  # angular size of the main light (scene.json: light.radius), part of the GGX alpha
FX, C = 443.405, 256.0  # the common intrinsics of the 512x512 frames
BUCKETS = ((2.0, 3.0, "2r-3r"), (3.0, 5.0, "3r-5r"), (5.0, 8.01, "5r-8r"))


def sequences(split, root=LOCAL):
    return sorted(d.name for d in (root / split).iterdir() if (d / "scene.json").exists())


class Seq:
    """Metadata of one sequence; frames are read on demand."""

    def __init__(self, split, name, root=LOCAL):
        self.split, self.name = split, name
        self.root = Path(root) / split / name
        self.meta = io.load_json(self.root / "scene.json")
        self.poses = io.load_json(self.root / "poses.json")["frames"]
        self.frames = io.load_json(self.root / "frames.json")
        self.variants = list(self.meta["variants"])
        self.cfg = sensor.SensorConfig(**self.meta["sensor"])
        assert self.meta["camera"]["height"] == RES and self.meta["camera"]["width"] == RES, "block statistics assume 512"
        self._vig = None

    def __len__(self):
        return len(self.poses)

    def dist(self, k):
        return float(self.poses[k]["dist"])

    def c2w(self, k):
        return np.array(self.poses[k]["c2w"], dtype=np.float64)

    def exposure(self, k, v):
        return float(self.frames["frames"][k]["exposure"][v])

    def gain(self, v):
        return np.asarray(self.frames["gain"][v], dtype=np.float32)

    def vig(self):
        """The sensor's vignetting map (h, w), the same for every frame (mvds.sensor.Sensor.vignette)."""
        if self._vig is None:
            y, x = np.meshgrid(np.linspace(-1, 1, RES), np.linspace(-1, 1, RES), indexing="ij")
            self._vig = np.clip(1 - self.cfg.vignetting * (x * x + y * y) / 2, 0.2, 1.0).astype(np.float32)
        return self._vig


# --------------------------------------------------------------------------- frame index (block statistics)
def _blocks(a):
    return a.reshape(RES // BLOCK, BLOCK, RES // BLOCK, BLOCK).sum(axis=(1, 3)).astype(np.uint8)


def frame_stats(root, k, variants):
    depth = io.load(root / f"gbuf/{k:06d}.nds")["depth"][0]
    out = [_blocks(depth > 0)] + [_blocks(io.load_png(root / f"mask/{v}/{k:06d}.png")[..., 0] > 127) for v in variants]
    return out


def build_index(variants=("L0", "L2r", "L5"), splits=SPLITS, workers=24, root=LOCAL):
    """Per frame: object pixels and highlight pixels per 8x8 block, for every variant's mask."""
    idx = {}
    for split in splits:
        idx[split] = {}
        for name in sequences(split, root):
            s = Seq(split, name, root)
            with ThreadPoolExecutor(workers) as ex:
                rows = list(ex.map(lambda k: frame_stats(s.root, k, variants), range(len(s))))
            rec = dict(obj=np.stack([r[0] for r in rows]), dist=np.array([p["dist"] for p in s.poses], dtype=np.float32))
            for i, v in enumerate(variants):
                rec[f"hl_{v}"] = np.stack([r[i + 1] for r in rows])
            idx[split][name] = rec
            print(f"index {split}/{name}: object {rec['obj'].sum() / (len(s) * (RES // BLOCK)**2):.3f} of the frame, "
                  + " ".join(f"{v} highlights {rec[f'hl_{v}'].sum() / max(rec['obj'].sum(), 1):.3%} of the object" for v in variants), flush=True)
    torch.save(idx, INDEX)
    return idx


def load_index():
    return torch.load(INDEX, weights_only=False) if INDEX.exists() else build_index()  # our own file: numpy arrays


class FrameCrops:
    """Windows of SIZES x SIZES with at least ``min_obj`` of their area on the object, in every frame of one sequence."""

    def __init__(self, rec, variant, sizes=SIZES, min_obj=0.35, min_hl=10):
        self.sizes = sizes
        self.obj = {c: self._windows(rec["obj"], c // BLOCK) for c in sizes}
        self.hl = {c: self._windows(rec[f"hl_{variant}"], c // BLOCK) for c in sizes}
        self.valid = {c: self.obj[c] >= min_obj * c * c for c in sizes}
        self.has_hl = {c: self.hl[c] >= min_hl for c in sizes}
        self.dist = rec["dist"]
        self.frames = np.nonzero(np.any([self.valid[c].any((1, 2)) for c in sizes], axis=0))[0]

    @staticmethod
    def _windows(blk, b):
        z = np.zeros((blk.shape[0], RES // BLOCK + 1, RES // BLOCK + 1), dtype=np.int32)
        z[:, 1:, 1:] = blk.astype(np.int32).cumsum(1).cumsum(2)
        return z[:, b:, b:] - z[:, :-b, b:] - z[:, b:, :-b] + z[:, :-b, :-b]

    def pick(self, rng, k, p_highlight=0.5):
        """(size, top, left) of a crop in frame k; with probability ``p_highlight`` one that contains highlights."""
        avail = [c for c in self.sizes if self.valid[c][k].any()]
        w = np.array([SIZE_WEIGHTS[self.sizes.index(c)] for c in avail], dtype=np.float64)
        c = avail[int(rng.choice(len(avail), p=w / w.sum()))]
        hl = self.valid[c][k] & self.has_hl[c][k]
        use_hl = bool(hl.any()) and rng.random() < p_highlight
        pos = np.nonzero(hl if use_hl else self.valid[c][k])
        i = int(rng.integers(len(pos[0])))
        top = min(int(pos[0][i]) * BLOCK + int(rng.integers(BLOCK)), RES - c)
        left = min(int(pos[1][i]) * BLOCK + int(rng.integers(BLOCK)), RES - c)
        return c, top, left

    def best(self, k):
        """(size, top, left) of the window with the largest fraction of object pixels (deterministic): evaluation crops."""
        best = (-1.0, None, 0, 0)
        for c in self.sizes:
            frac = self.obj[c][k] / (c * c)
            i = int(np.argmax(frac))
            if frac.flat[i] > best[0] + 1e-9:
                best = (float(frac.flat[i]), c, (i // frac.shape[1]) * BLOCK, (i % frac.shape[1]) * BLOCK)
        return best[1:]


_cache: dict = {}


def crops(split, name, variant="L0", sizes=SIZES, min_obj=0.35, min_hl=10):
    key = (split, name, variant, sizes, min_obj, min_hl)
    if key not in _cache:
        _cache[key] = (Seq(split, name), FrameCrops(load_index()[split][name], variant, sizes, min_obj, min_hl))
    return _cache[key]


# --------------------------------------------------------------------------- reading frames
def _srgb(x):
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - 0.055)


def _specular(hdr, diffuse, cam):
    """Display-space specular: srgb(hdr * cam) - srgb(diffuse * cam), clipped to [0, 1] (cam: gain x exposure x vignette)."""
    return np.clip(_srgb(hdr * cam) - _srgb(diffuse * cam), 0, 1)


def _fit(t):
    """(C, h, w) -> (C, OUT, OUT) by area averaging (identity at the output size)."""
    return t if t.shape[-1] == OUT else F.interpolate(t[None].float(), size=(OUT, OUT), mode="area")[0]


def load_gbuf(seq, k, v, top, left, size):
    """G-buffer of one crop in the model's camera frame (x right, y down, z towards the camera), float32 (C, size, size):
    albedo 3, roughness 1, specular weight 1, metalness 1, normal 3, depth 1, object mask 1, GGX alpha 1."""
    g = io.load(seq.root / f"gbuf/{k:06d}.nds")
    sl = np.s_[top:top + size, left:left + size]
    n_w = g["normal"][:, top:top + size, left:left + size].astype(np.float32) / 32767.0
    n_c = np.einsum("ji,jhw->ihw", seq.c2w(k)[:3, :3], n_w)  # world -> camera: R^T n
    n_c[2] = -n_c[2]  # the dataset's camera frame is OpenCV (z forward); the model's normals face +z, towards the camera
    depth = g["depth"][:, top:top + size, left:left + size].astype(np.float32)
    rough = g["mat"][:1, top:top + size, left:left + size].astype(np.float32)
    rows, cols = np.meshgrid(np.arange(top, top + size, dtype=np.float32) + 0.5, np.arange(left, left + size, dtype=np.float32) + 0.5, indexing="ij")
    light_dist = np.sqrt(depth[0] ** 2 * (1 + ((rows - C) ** 2 + (cols - C) ** 2) / FX**2))  # the main light sits at the camera
    alpha = np.sqrt(np.maximum(rough[0] ** 4 + (LIGHT_RADIUS / np.maximum(light_dist, 1e-6)) ** 2, 0.05**4))[None]
    return torch.from_numpy(np.concatenate([g["albedo"][:, top:top + size, left:left + size].astype(np.float32), g["mat"][:, top:top + size, left:left + size].astype(np.float32),
                                           n_c, depth, (depth > 0).astype(np.float32), alpha], 0).copy())


def pack_g(g):
    """The G-buffer at the output size: area averages, unit normals, a firm object mask."""
    g = {key: _fit(g[sl]) for key, sl in dict(albedo=slice(0, 3), roughness=slice(3, 4), specular=slice(4, 5), metalness=slice(5, 6),
                                               normal=slice(6, 9), depth=slice(9, 10), obj=slice(10, 11), alpha=slice(11, 12)).items()}
    g["normal"] = F.normalize(g["normal"], dim=0, eps=1e-6)
    g["obj"] = (g["obj"] >= 0.5).float()
    return g


def load_crop(seq, k, v, c, top, left, gbuf=False):
    """One crop of side c at (top, left), resampled to OUT x OUT: x = uint8 (7, OUT, OUT) [A3 | D3 | T1];
    s = float16 (3, OUT, OUT), the display-space specular in [0, 1] (half precision, not 8-bit: the weak skirt outside
    the mask is a few thousandths of the range); with ``gbuf`` also the G-buffer."""
    sl = np.s_[top:top + c, left:left + c]
    r = seq.root
    cam = seq.gain(v).reshape(3, 1, 1) * seq.exposure(k, v) * seq.vig()[None]
    s = _specular(io.load(r / f"hdr/{v}/{k:06d}.nds")["hdr"].astype(np.float32),
                  io.load(r / f"diffuse/{v}/{k:06d}.nds")["diffuse"].astype(np.float32), cam)[:, top:top + c, left:left + c]
    x = torch.from_numpy(np.concatenate([io.load_png(r / f"rgb/{v}/{k:06d}.png")[sl], io.load_png(r / f"gt/{v}/{k:06d}.png")[sl],
                                         io.load_png(r / f"mask/{v}/{k:06d}.png")[sl][..., :1]], -1).transpose(2, 0, 1).copy())
    if c != OUT:  # image channels: area average; the mask: majority of the object pixels in the output pixel
        x = torch.cat([(_fit(x[:6].float()) + 0.5).clamp(0, 255).byte(), 255 * (_fit(x[6:7].float()) >= 127.5).byte()])
    out = dict(x=x, s=_fit(torch.from_numpy(np.ascontiguousarray(s))).half(), meta=(k, top, left, seq.dist(k), c))
    if gbuf:
        out["g"] = pack_g(load_gbuf(seq, k, v, top, left, c))
    return out


def resample_frame(rgb, gt, hl, obj, size):
    """A frame of load_frame at another resolution: images by area averaging (PIL's BOX filter, uint8 again), masks
    where at least half of the output pixel is set."""
    im = lambda a: np.asarray(Image.fromarray(np.ascontiguousarray(a)).resize((size, size), Image.BOX))  # noqa: E731
    mk = lambda a: np.asarray(Image.fromarray(np.ascontiguousarray(a * 255).astype(np.uint8)).resize((size, size), Image.BOX)) >= 128  # noqa: E731
    return im(rgb), im(gt), mk(hl), mk(obj)


def load_frame(seq, k, v):
    """A full frame for evaluation: rgb, gt, highlight mask, object mask (depth > 0) - uint8 / bool, numpy."""
    r = seq.root
    rgb, gt = io.load_png(r / f"rgb/{v}/{k:06d}.png"), io.load_png(r / f"gt/{v}/{k:06d}.png")
    m = io.load_png(r / f"mask/{v}/{k:06d}.png")[..., 0] > 127
    obj = io.load(r / f"gbuf/{k:06d}.nds")["depth"][0] > 0
    return rgb, gt, m, obj


# --------------------------------------------------------------------------- training samples
class SimCrops(torch.utils.data.Dataset):
    """Random crops of one split: each item is one crop of a random frame that has valid windows."""

    def __init__(self, split, variant="L0", length=20000, sizes=SIZES, min_obj=0.35, min_hl=10, p_highlight=0.5, gbuf=False):
        self.split, self.variant, self.length, self.gbuf = split, variant, length, gbuf
        self.sizes, self.min_obj, self.min_hl, self.p_highlight = tuple(sizes), min_obj, min_hl, p_highlight
        idx = load_index()[split]
        self.names = sorted(idx)
        self.weights = np.array([max(len(crops(split, n, variant, self.sizes, min_obj, min_hl)[1].frames), 1) for n in self.names], dtype=np.float64)
        self.weights /= self.weights.sum()

    def __len__(self):
        return self.length

    def spec(self, rng):
        name = self.names[int(rng.choice(len(self.names), p=self.weights))]
        seq, fc = crops(self.split, name, self.variant, self.sizes, self.min_obj, self.min_hl)
        k = int(fc.frames[rng.integers(len(fc.frames))])
        return (seq, k, self.variant) + fc.pick(rng, k, self.p_highlight)

    def __getitem__(self, i):
        return load_crop(*self.spec(np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,))))), gbuf=self.gbuf)


def sim_batch(items, device):
    """A float batch (B, 10, OUT, OUT) in the SHIQ layout [A3 | D3 | S3 | T1], on the device."""
    return torch.cat([torch.stack([it["x"] for it in items]).to(device).float() / 255,
                      torch.stack([it["s"] for it in items]).to(device).float()], 1)


def sim_gbuffer(items, device):
    """Stacked G-buffer of the crops on the device (None when they carry none)."""
    if "g" not in items[0]:
        return None
    return {key: torch.stack([it["g"][key] for it in items]).to(device) for key in items[0]["g"]}


def sim_loader(split, variant="L0", workers=6, **kw):
    """DataLoader of single crops; recreate the iterator when it is exhausted."""
    ds = SimCrops(split, variant, **kw)
    return torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=workers,
                                       worker_init_fn=lambda _: torch.set_num_threads(1), persistent_workers=workers > 0)


def eval_crops(split, variant="L0", every=8, sizes=SIZES, min_obj=0.35, min_hl=10):
    """Fixed evaluation set: in every ``every``-th frame of the split, the window with the largest fraction of object
    pixels.  uint8 (N, 10, OUT, OUT) in the SHIQ layout, the object mask (N, 1, OUT, OUT), the distances, the sizes."""
    xs, objs, dist, cs = [], [], [], []
    for name in sequences(split):
        seq, fc = crops(split, name, variant, tuple(sizes), min_obj, min_hl)
        for k in range(0, len(seq), every):
            if k not in fc.frames:
                continue
            c, top, left = fc.best(k)
            item = load_crop(seq, k, variant, c, top, left, gbuf=True)
            xs.append(torch.cat([item["x"], item["s"]]))
            objs.append(item["g"]["obj"])
            dist.append(seq.dist(k))
            cs.append(c)
    return torch.stack(xs), torch.stack(objs), np.array(dist, dtype=np.float32), np.array(cs)


# --------------------------------------------------------------------------- metrics
def psnr_masked(pred, gt, mask, eps=1e-12):
    """Per-image PSNR over the masked pixels; 0 where the mask is empty.
    pred / gt (B, C, H, W), mask (B, 1, H, W).  The channel sum is made four-dimensional before the mask is applied:
    as a (B, H, W) tensor it would broadcast against (B, 1, H, W) into (B, B, H, W) and add the other images' errors
    (PSNR 10 log10(B) too low for every image but the first; correct only for a batch of one)."""
    err = ((pred - gt).square().sum(1)[:, None] * mask).flatten(1).sum(1) / (3 * mask.flatten(1).sum(1).clamp(min=1))
    return -10 * err.clamp(min=eps).log10().masked_fill(mask.flatten(1).sum(1) == 0, 0.0)


def ssim_map(pred, gt):
    """Per-pixel SSIM (mean over channels), same window and formula as lrc_train.batch_ssim (11x11, reflect)."""
    pred, gt = pred.float().clamp(0, 1), gt.float().clamp(0, 1)
    p, t = F.pad(pred, (5, 5, 5, 5), mode="reflect"), F.pad(gt, (5, 5, 5, 5), mode="reflect")
    mp, mt = F.avg_pool2d(p, 11, 1), F.avg_pool2d(t, 11, 1)
    vp, vt = F.avg_pool2d(p.square(), 11, 1) - mp.square(), F.avg_pool2d(t.square(), 11, 1) - mt.square()
    cov = F.avg_pool2d(p * t, 11, 1) - mp * mt
    c1, c2 = 0.01**2, 0.03**2
    return (((2 * mp * mt + c1) * (2 * cov + c2)) / ((mp.square() + mt.square() + c1) * (vp + vt + c2) + 1e-12)).mean(1, keepdim=True)


def frame_metrics(pred, inp, gt, hl, obj):
    """PSNR of ``pred`` and of the input over the object, PSNR inside and outside the highlight mask (object pixels
    only), and SSIM over object pixels whose 11x11 window lies entirely on the object.
    pred / inp / gt (B,3,H,W) in [0,1]; hl, obj (B,1,H,W) bool."""
    out = dict(psnr=psnr_masked(pred, gt, obj), input_psnr=psnr_masked(inp, gt, obj))
    out["in"] = psnr_masked(pred, gt, obj & hl)
    out["out"] = psnr_masked(pred, gt, obj & ~hl)
    inner = F.avg_pool2d(obj.float(), 11, 1, padding=5) > 0.999
    sm = ssim_map(pred, gt)
    out["ssim"] = ((sm * inner).flatten(1).sum(1) / inner.flatten(1).sum(1).clamp(min=1)).masked_fill(inner.flatten(1).sum(1) == 0, 0.0)
    out["hl_frac"] = (obj & hl).flatten(1).sum(1) / obj.flatten(1).sum(1).clamp(min=1)  # of the object pixels
    out["obj_px"] = obj.flatten(1).sum(1)
    return out


def bucket(d):
    for lo, hi, name in BUCKETS:
        if lo <= d < hi:
            return name
    return "other"
