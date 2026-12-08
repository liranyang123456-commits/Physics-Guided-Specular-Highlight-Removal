"""Multi-frame samples of the v2 dataset for a learned model: the coaxial (L0) frame k with its neighbours at fixed
offsets, the specular-free image of k, and the true correspondence from k to every neighbour (from the stored depth and
poses; the same projection as oracle_fusion_v2.py and recover.py).

    python -I -u mv2_data.py <sequence dir> [--frame 128]     # one crop drawn to scratch/mv2_sample.png, the flows printed
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "多视图内窥镜数据集_v2"))
from mvds import io  # noqa: E402
from mvds.reader import Sequence  # noqa: E402

OFFSETS = {"video": (-28, -16, 16, 28), "orbit": (-64, -32, 32, 64), "approach": (-28, -16, 16, 28)}  # frame distances of the neighbours
_OFFSETS_K4 = dict(OFFSETS)
OFFSETS_K6 = {"video": (-40, -28, -16, 16, 28, 40), "orbit": (-96, -64, -32, 32, 64, 96),
              "approach": (-40, -28, -16, 16, 28, 40)}  # the mf_knn curve is unsaturated at k=4 (实验记录 §12.7)


def set_neighbours(k):
    """Switch the neighbour count globally - call before any Seq / Trainset / eval_items is built (they read OFFSETS at
    construction).  The k=6 offsets stay inside FlowNet's search budget (displacements up to 148 px)."""
    global OFFSETS
    OFFSETS = OFFSETS_K6 if k == 6 else _OFFSETS_K4
SIZES = (192, 256, 320)  # crops at the native resolution
MIN_OBJ, MIN_HL, P_HL = 0.35, 10, 0.5  # object fraction a crop needs, highlight pixels a highlight crop needs, how often one is drawn
ROOT = HERE.parent / "多视图内窥镜数据集_v2" / "data_v2"


def load_frames(seq, ks, workers=12):
    """rgb, gt (F, H, W, 3) uint8; depth (F, H, W) float32; the L0 highlight mask (F, H, W) bool - in shared memory, so
    that the loader workers read them without a copy."""
    def one(k):
        r = seq.root
        return (io.load_png(r / f"rgb/L0/{k:06d}.png"), io.load_png(r / f"gt/L0/{k:06d}.png"),
                io.load(r / f"gbuf/{k:06d}.nds")["depth"][0], io.load_png(r / f"mask/L0/{k:06d}.png")[..., 0] > 127)
    with ThreadPoolExecutor(workers) as pool:
        items = list(pool.map(one, ks))
    out = {name: torch.from_numpy(np.stack([it[i] for it in items])) for i, name in enumerate(("rgb", "gt", "depth", "hl"))}
    return {name: t.share_memory_() for name, t in out.items()}


class Seq:
    """One sequence with the frames a multi-frame sample needs in memory: the reference frames every 4th from 64 on
    (the offsets are multiples of 4), and their neighbours."""

    def __init__(self, root, in_memory=True):
        self.seq = Sequence(root)
        self.path, self.offs = self.seq.path, OFFSETS[self.seq.path]
        far = max(abs(o) for o in self.offs)
        start = max(64, ((far + 3) // 4) * 4)  # the first reference whose farthest neighbour exists (k=4: 64 as before;
        # k=6 orbit reaches ±96, where starting at 64 asked for frame -32 and crashed on load, 12-08)
        self.refs = list(range(start, len(self.seq) - far, 4))
        self.ks = sorted({k + o for k in self.refs for o in self.offs} | set(self.refs))
        self.where = {k: i for i, k in enumerate(self.ks)}
        self.fx, self.cx, self.fy, self.cy = (float(self.seq.K[0, 0]), float(self.seq.K[0, 2]), float(self.seq.K[1, 1]), float(self.seq.K[1, 2]))
        self.frames = load_frames(self.seq, self.ks) if in_memory else None
        if self.frames is not None:
            obj = (self.frames["depth"] > 0).float()
            self.hl4 = F.avg_pool2d(self.frames["hl"].float()[:, None], 4)[:, 0] * 16  # highlight pixels per 4x4 block
            # integral images: the object fraction and the highlight count of any window of whole blocks, by a difference of four
            self.obj_int = self.integral(F.avg_pool2d(obj[:, None], 4)[:, 0])
            self.hl_int = self.integral(self.hl4)

    @staticmethod
    def integral(m):
        return F.pad(m.double().cumsum(1).cumsum(2), (1, 0, 1, 0))

    @staticmethod
    def window_sums(integral, b):
        """Sums over every b x b window of blocks, at the window's top left block."""
        return integral[:, b:, b:] - integral[:, :-b, b:] - integral[:, b:, :-b] + integral[:, :-b, :-b]

    def frame(self, k, name):
        """One array of frame k from memory, or from disk when the sequence is not held in memory (the same tensors:
        rgb, gt (H, W, 3) uint8; depth (H, W) float32; hl (H, W) bool)."""
        if self.frames is not None:
            return self.frames[name][self.where[k]]
        r = self.seq.root
        return torch.from_numpy(np.ascontiguousarray({"rgb": lambda: io.load_png(r / f"rgb/L0/{k:06d}.png"),
                                                      "gt": lambda: io.load_png(r / f"gt/L0/{k:06d}.png"),
                                                      "depth": lambda: io.load(r / f"gbuf/{k:06d}.nds")["depth"][0],
                                                      "hl": lambda: io.load_png(r / f"mask/L0/{k:06d}.png")[..., 0] > 127}[name]()))

    def windows(self, k, c):
        """(object fraction, highlight pixel count) of every c x c window whose top left is a 4x4 block corner."""
        b = c // 4
        return (self.window_sums(self.obj_int[self.where[k]][None], b)[0] / (b * b), self.window_sums(self.hl_int[self.where[k]][None], b)[0])

    def window(self, k, c, rng):
        """A random c x c window of frame k with at least MIN_OBJ of its area on the object; with probability P_HL one
        that contains at least MIN_HL highlight pixels (when there is one)."""
        obj, hl = self.windows(k, c)
        ok, has = obj >= MIN_OBJ, hl >= MIN_HL
        pick = ok & has if has.any() and rng.random() < P_HL else ok
        if not pick.any():
            return None
        top, left = (int(v) * 4 for v in map(int, rng.choice(torch.nonzero(pick).numpy())))
        top += int(rng.integers(min(4, 512 - c - top + 1)))
        left += int(rng.integers(min(4, 512 - c - left + 1)))
        return top, left

    def best_window(self, k, c):
        """(top, left) of the c x c window of frame k with the largest fraction of object pixels, among the windows whose
        top left is a 4 px grid point: the evaluation window of the single-image model (the rule of simlib.eval_crops)."""
        if self.frames is None:
            obj = (self.frame(k, "depth") > 0).double()
            frac = self.window_sums(self.integral(F.avg_pool2d(obj[None, None], 4)[:, 0]), c // 4)[0] / (c // 4) ** 2  # one 4 px block per cell
        else:
            frac = self.windows(k, c)[0]
        i = int(frac.argmax())
        return (i // frac.shape[1]) * 4, (i % frac.shape[1]) * 4

    def correspondence(self, k, j, top, left, c):
        """Flow (2, c, c) in pixels from every pixel of the crop of frame k to frame j, and whether the point is seen there:
        inside the image, in front of what is stored, and on the object (1, c, c)."""
        depth = self.frame(k, "depth")[top:top + c, left:left + c].double()
        gy, gx = torch.meshgrid(torch.arange(c, dtype=torch.float64), torch.arange(c, dtype=torch.float64), indexing="ij")
        x, y = gx + left + 0.5, gy + top + 0.5
        rays = torch.stack([(x - self.cx) / self.fx, (y - self.cy) / self.fy, torch.ones_like(x)], -1) * depth[..., None]
        c0, c1 = self.seq.c2w(k).double(), self.seq.c2w(j).double()
        cam = (rays @ c0[:3, :3].T + c0[:3, 3] - c1[:3, 3]) @ c1[:3, :3]
        z = cam[..., 2].clamp(min=1e-6)
        u, v = self.fx * cam[..., 0] / z + self.cx, self.fy * cam[..., 1] / z + self.cy
        iu, iv = (u - 0.5).long().clamp(0, 511), (v - 0.5).long().clamp(0, 511)
        d = self.frame(j, "depth")[iv, iu]
        seen = (depth > 0) & (u >= 1) & (u <= 510) & (v >= 1) & (v <= 510) & (d > 0) & ((d - z).abs() < 0.015 * z + 0.004)
        return torch.stack([u - x, v - y], 0).float(), seen[None]

    def sample(self, k, top, left, c, aug=0):
        """The crop of the reference frame, its specular-free image, masks, the neighbours, flows and visibility - one
        dihedral transform `aug` (0..7) of all of them."""
        sl = (slice(top, top + c), slice(left, left + c))
        img = lambda name, kk: self.frame(kk, name)[sl].permute(2, 0, 1).float() / 255  # noqa: E731
        fl, vi = zip(*[self.correspondence(k, k + o, top, left, c) for o in self.offs])
        out = dict(ref=img("rgb", k), gt=img("gt", k), obj=self.frame(k, "depth")[sl][None] > 0, hl=self.frame(k, "hl")[sl][None],
                   nb=torch.stack([img("rgb", k + o) for o in self.offs]), flow=torch.stack(fl), vis=torch.stack(vi).float())
        if aug:
            a = dihedral_matrix(aug)
            out["flow"] = torch.einsum("ab,nbhw->nahw", a, dihedral(out["flow"], aug))
            out = {key: dihedral(val, aug) for key, val in out.items() if key != "flow"} | dict(flow=out["flow"])
        return out


def warp(x, flow):
    """Sample x at every pixel moved by `flow` (pixels; x along the width, y along the height; pixel i at index i)."""
    h, w = x.shape[-2:]
    gy, gx = torch.meshgrid(torch.arange(h, device=x.device, dtype=x.dtype), torch.arange(w, device=x.device, dtype=x.dtype), indexing="ij")
    grid = torch.stack([gx[None] + flow[:, 0], gy[None] + flow[:, 1]], -1)
    grid = 2 * grid / torch.tensor([w - 1, h - 1], device=x.device, dtype=x.dtype) - 1
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True)


def dihedral(x, aug):
    """Bit 1: horizontal flip, bit 2: vertical flip, bit 4: transpose (in that order)."""
    if aug & 4:
        x = x.transpose(-2, -1)
    if aug & 2:
        x = x.flip(-2)
    if aug & 1:
        x = x.flip(-1)
    return x


def dihedral_matrix(aug):
    """The linear map of displacements under the same transform."""
    a = torch.eye(2)
    for bit, m in ((4, [[0.0, 1.0], [1.0, 0.0]]), (2, [[1.0, 0.0], [0.0, -1.0]]), (1, [[-1.0, 0.0], [0.0, 1.0]])):
        if aug & bit:
            a = a.new_tensor(m) @ a
    return a


class Crops(torch.utils.data.Dataset):
    """Random crops of the reference frames of a split: one item is one crop of one frame of one sequence.  The crop
    size is the same for a whole batch (it depends on the item's batch), so that the batch stacks."""

    def __init__(self, split="train", root=ROOT, length=20000, sizes=SIZES, paths=("orbit", "video", "approach"), aug=True, seed=0, batch=1):
        self.sizes, self.length, self.aug, self.batch, self.rng = tuple(sizes), length, aug, batch, np.random.default_rng(seed)
        folders = sorted(p for p in Path(root, split).iterdir() if (p / f"rgb/L0/{511:06d}.png").exists())
        self.seqs = [Seq(p) for p in folders if Sequence(p).path in paths]

    def __len__(self):
        return self.length

    def __getitem__(self, item):
        c = self.sizes[(item // self.batch) % len(self.sizes)]
        while True:
            s = self.seqs[int(self.rng.integers(len(self.seqs)))]
            k = s.refs[int(self.rng.integers(len(s.refs)))]
            w = s.window(k, c, self.rng)
            if w is not None:
                return s.sample(k, *w, c, int(self.rng.integers(8)) if self.aug else 0)


def eval_items(root=ROOT, split="val", every=8, paths=("video", "orbit", "approach"), in_memory=True):
    """Whole frames of a split for evaluation: every `every`-th reference frame of every sequence, as (sequence, frame,
    sample) in a list; the samples of one sequence share its frames in memory."""
    out = []
    for p in sorted(Path(root, split).iterdir()):
        if not (p / f"rgb/L0/{511:06d}.png").exists() or Sequence(p).path not in paths:
            continue
        s = Seq(p, in_memory)
        out += [(s, k, s.sample(k, 0, 0, 512)) for k in s.refs[::every]]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("root")
    p.add_argument("--frame", type=int, default=128)
    a = p.parse_args()
    s = Seq(a.root)
    rng = np.random.default_rng(0)
    print(f"{Path(a.root).name}: path {s.path}, {len(s.refs)} reference frames, {len(s.ks)} frames in memory, "
          f"{sum(t.numel() * t.element_size() for t in s.frames.values()) / 2**20:.0f} MiB")
    k = min(a.frame, s.refs[-1])
    top, left = s.window(k, 256, rng)
    x = s.sample(k, top, left, 256)
    print({key: tuple(val.shape) for key, val in x.items()})
    for o, img, fl, vi in zip(s.offs, x["nb"], x["flow"], x["vis"]):
        on = x["obj"][0] & (vi[0] > 0)
        moved = warp(img[None], fl[None])[0]
        quiet = on & ~x["hl"][0] & ~(moved.amax(0) >= 250 / 255)
        psnr = -10 * ((moved - x["ref"]).square().sum(0)[quiet].mean() / 3).log10().item()
        print(f"  neighbour {o:+d}: flow on the object (x) {fl[0][on].min():+.1f} .. {fl[0][on].max():+.1f}, (y) {fl[1][on].min():+.1f} .. {fl[1][on].max():+.1f} px; "
              f"seen {100 * vi[0][x['obj'][0]].mean():.1f}% of the object; the neighbour warped by it against the reference on "
              f"{int(quiet.sum())} clean visible pixels: {psnr:.1f} dB; highlight {100 * x['hl'].float().mean():.2f}% of the crop")
    from PIL import Image
    grid = torch.cat([x["ref"], *x["nb"], x["gt"]], -1)
    Image.fromarray((grid.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)).save(HERE / "scratch" / "mv2_sample.png")
    print("wrote scratch/mv2_sample.png: reference | neighbours | ground truth")
