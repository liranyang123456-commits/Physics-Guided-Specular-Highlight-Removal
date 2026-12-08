#!/usr/bin/env python3
"""Light-axis training of the DHAN+Physics single-image branch on SHIQ.

Drop-in replacement for ``scripts/train_shiq_pro.py`` (same model, losses and optimizer), with three changes:

1. In-memory uint8 cache of the SHIQ splits. The original loader reads four PNG files per sample through WSL's
   ``/mnt`` with ``num_workers=0`` (72 ms per sample) and its augmentation seed is ``(index, id(dataset))``, so every
   image receives the same flip / rotation / brightness jitter in every epoch.
2. Gradient checkpointing of the DHAN blocks. The original forward keeps ~5.7 GiB of activations per 200x200 sample
   and spills into Windows shared memory on a 24 GiB GPU. The checkpointed forward is numerically the same function.
3. Training along the light axis (``--aug sweep``). A SHIQ pair is one scene with an extra light switched on (A) and
   off (D); in display space A = clip(D + S) holds exactly. Re-lighting the specular layer only,
   ``I_lambda = clip(D + lambda * S)``, keeps the diffuse target and rescales the specular response of every surface
   point by the same factor (a stronger or weaker highlight-only light). Note that a change of the total light
   intensity would scale D as well (``clip(lambda * A)`` with target ``lambda * D``); that is not what this does.

Model selection uses the validation half only (ids 14001-14500). The held-out test half (14501-15000) is read only
when ``--eval-test`` is given. ``--selftest`` builds the caches and checks the loader and the checkpointed forward
against the original implementation, then exits.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROJ = Path("/mnt/g/SpecularReflectionRemoving/mvbrdf_shr")
SHIQ = Path("/mnt/g/SpecularReflectionRemoving/data/raw/SHIQ_extracted/SHIQ_data_10825")
DHAN_WEIGHTS = PROJ / "baselines_ext" / "DHAN-SHR" / "weights" / "model.pth"
PHYSICS_INIT = PROJ / "outputs" / "sota_pro" / "best.pt"
CACHE_DIR = Path("/root/zc_cache")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJ))

from mvbrdf_shr.losses_pro import LossWeights, total_loss  # noqa: E402
from mvbrdf_shr.models.pipeline_pro import MVBRDFSHRPro  # noqa: E402
from mvbrdf_shr.models.restorer import load_dhan_weights  # noqa: E402

SPLITS = {"train": ("train", 1, 9825), "val": ("test", 14001, 14500), "test": ("test", 14501, 15000)}
LEGACY_SEED = 20260723


# --------------------------------------------------------------------------- data
def _read(i: int, folder: Path):
    n = f"{i:05d}"
    with Image.open(folder / f"{n}_A.png") as im:
        a = np.asarray(im.convert("RGB"))
    with Image.open(folder / f"{n}_D.png") as im:
        d = np.asarray(im.convert("RGB"))
    with Image.open(folder / f"{n}_S.png") as im:
        s = np.asarray(im.convert("RGB"))
    with Image.open(folder / f"{n}_T.png") as im:
        t = np.asarray(im.convert("L"))
    return a, d, s, t[..., None]


def build_cache(split: str, workers: int = 32) -> dict:
    name, lo, hi = SPLITS[split]
    folder = SHIQ / name
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(lambda i: _read(i, folder), range(lo, hi + 1)))
    pack = lambda k: torch.from_numpy(np.stack([r[k] for r in rows])).permute(0, 3, 1, 2).contiguous()  # noqa: E731
    data = {"A": pack(0), "D": pack(1), "S": pack(2), "T": pack(3), "ids": (lo, hi)}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_DIR / f"shiq200_{split}.pt.tmp"
    torch.save(data, tmp)
    tmp.replace(CACHE_DIR / f"shiq200_{split}.pt")
    print(f"cache {split}: {len(rows)} samples built in {time.time() - t0:.0f}s", flush=True)
    return data


class RamSHIQ:
    """All four SHIQ layers of one split as a pinned uint8 tensor (N, 10, H, W) = [A3 | D3 | S3 | T1]."""

    def __init__(self, split: str):
        path = CACHE_DIR / f"shiq200_{split}.pt"
        data = torch.load(path) if path.exists() else build_cache(split)
        self.x = torch.cat([data["A"], data["D"], data["S"], data["T"]], 1).pin_memory()

    def __len__(self) -> int:
        return self.x.shape[0]

    def take(self, index) -> torch.Tensor:
        return self.x[torch.as_tensor(index, dtype=torch.long)]

    def batch(self, index, device) -> torch.Tensor:
        """Float batch (B, 10, H, W) in [0, 1]."""
        return self.take(index).to(device, non_blocking=True).float().div_(255.0)


def _turn(x: torch.Tensor, flip: bool, rot: int) -> None:
    """Flip and rotate one sample in place (same transforms as the original adapter)."""
    if flip:
        x.copy_(torch.flip(x, dims=[-1]))
    if rot:
        x.copy_(torch.rot90(x, rot, dims=[-2, -1]))


def augment_legacy(x: torch.Tensor, index) -> torch.Tensor:
    """Original adapter semantics: per-image fixed flip / rotation and input-only brightness jitter."""
    for b in range(x.shape[0]):
        rng = random.Random((int(index[b]), LEGACY_SEED))
        flip = rng.random() < 0.5
        rot = rng.choice([0, 1, 2, 3])
        _turn(x[b], flip, rot)
        if rng.random() < 0.3:
            x[b, 0:3] = (x[b, 0:3] * rng.uniform(0.85, 1.15)).clamp_(0, 1)
    return x


def augment_random(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Fresh flip / rotation per sample and step, the same for A, D, S and T."""
    flip = torch.rand(x.shape[0], generator=gen, device=x.device) < 0.5
    rot = torch.randint(0, 4, (x.shape[0],), generator=gen, device=x.device)
    for b in range(x.shape[0]):
        _turn(x[b], bool(flip[b]), int(rot[b]))
    return x


def resample_light(x: torch.Tensor, lam_min: float, lam_max: float, p_sweep: float, gen: torch.Generator):
    """I_lambda = clip(D + lambda * S): the dataset's own generative rule with a rescaled light.

    SHIQ inputs satisfy A = clip(D + S) exactly (checked on all 9,825 training pairs) and S is the unclipped,
    single-channel specular layer. A fraction ``p_sweep`` of the samples is re-lit; the rest keep the captured
    image untouched. The captured mask belongs to the captured intensity only, so for a re-lit sample it is kept
    where the rescaled specular layer is still present (>= 0.05) and dropped elsewhere.
    """
    d, s, t = x[:, 3:6], x[:, 6:9], x[:, 9:10]
    sweep = (torch.rand(x.shape[0], generator=gen, device=x.device) < p_sweep).view(-1, 1, 1, 1)
    u = torch.rand(x.shape[0], generator=gen, device=x.device)
    lo, hi = torch.tensor(lam_min, device=x.device).log(), torch.tensor(lam_max, device=x.device).log()
    lam = torch.exp(torch.lerp(lo, hi, u)).view(-1, 1, 1, 1)
    img = (d + lam * s).clamp_(0, 1)
    spec = img - d
    x[:, 0:3] = torch.where(sweep, img, x[:, 0:3])
    x[:, 6:9] = torch.where(sweep, spec, s)
    x[:, 9:10] = torch.where(sweep, t * spec.amin(1, keepdim=True).ge(0.05), t)
    return x, lam.flatten()


# --------------------------------------------------------------------------- model
def _ckpt_seq(seq, x):
    for block in seq:
        x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
    return x


def checkpointed_dhan_forward(self, image, diffuse=None, mask=None, normal=None, albedo=None):
    """Same computation as DHANRestorer.forward, with each transformer block recomputed in backward."""
    p = self.proc
    # DHAN's FrequencyProcessor uses torch.fft; keep the whole DHAN pass in float32 (as the original does).
    with torch.autocast(device_type="cuda", enabled=False):
        image = image.float()
        feat = p.patch_embed(image)
        b, _, h, w = image.shape
        alb = torch.zeros(b, 3, h, w, device=image.device) if albedo is None else albedo.float()
        if normal is None:
            nrm = torch.zeros(b, 3, h, w, device=image.device)
            nrm[:, 2] = 1.0
        else:
            nrm = normal.float()
        msk = torch.zeros(b, 1, h, w, device=image.device) if mask is None else mask.float()
        feat = feat + self.phys_fuse(torch.cat([alb, nrm, msk], dim=1))
        e1 = _ckpt_seq(p.encoder_level1, feat)
        e2 = _ckpt_seq(p.encoder_level2, p.down1_2(e1))
        e3 = _ckpt_seq(p.encoder_level3, p.down2_3(e2))
        latent = _ckpt_seq(p.bottleneck, e3)
        d3 = _ckpt_seq(p.decoder_level3, p.reduce_chan_level3(torch.cat([latent, e3], dim=1)))
        d2 = _ckpt_seq(p.decoder_level2, p.reduce_chan_level2(torch.cat([p.up3_2(d3), e2], dim=1)))
        d1 = _ckpt_seq(p.decoder_level1, p.reduce_chan_level1(torch.cat([p.up2_1(d2), e1], dim=1)))
        ref = _ckpt_seq(p.refinement, d1)
        return (p.output(ref) + image).clamp(0, 1)


def build_model(args, device) -> MVBRDFSHRPro:
    model = MVBRDFSHRPro(resolution=200, base_ch=48, restorer_base=96, restorer_kind="dhan").to(device)
    original_forward = model.restorer.forward
    model.restorer.forward = checkpointed_dhan_forward.__get__(model.restorer)  # same function, less memory
    model.restorer.original_forward = original_forward
    if args.init:
        state = torch.load(args.init, map_location=device, weights_only=False)
        print("init", args.init, model.load_state_dict(state["model"], strict=True))
    else:
        # Original two-stage initialisation: physics heads of the distilled Pro checkpoint, then DHAN's own
        # weights in the restorer (zero-initialised physics side branch).
        missing, unexpected = model.load_state_dict(torch.load(PHYSICS_INIT, map_location=device, weights_only=False)["model"], strict=False)
        print(f"physics init {PHYSICS_INIT}: missing={len(missing)} unexpected={len(unexpected)}")
        print("DHAN weights loaded:", load_dhan_weights(model.restorer, str(DHAN_WEIGHTS)))
    return model


# --------------------------------------------------------------------------- metrics
def batch_ssim(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Same formula as mvbrdf_shr.metrics.ssim_torch (11x11 uniform window, reflect padding), batched."""
    pred, target = pred.float().clamp(0, 1), target.float().clamp(0, 1)
    pred = F.pad(pred, (5, 5, 5, 5), mode="reflect")
    target = F.pad(target, (5, 5, 5, 5), mode="reflect")
    mp, mt = F.avg_pool2d(pred, 11, 1), F.avg_pool2d(target, 11, 1)
    vp, vt = F.avg_pool2d(pred.square(), 11, 1) - mp.square(), F.avg_pool2d(target.square(), 11, 1) - mt.square()
    cov = F.avg_pool2d(pred * target, 11, 1) - mp * mt
    c1, c2 = 0.01**2, 0.03**2
    return (((2 * mp * mt + c1) * (2 * cov + c2)) / ((mp.square() + mt.square() + c1) * (vp + vt + c2) + 1e-12)).flatten(1).mean(1)


@torch.no_grad()
def evaluate(model, dataset: RamSHIQ, device, batch: int = 16, with_ssim: bool = True) -> dict:
    model.eval()
    ps, ss = [], []
    for start in range(0, len(dataset), batch):
        x = dataset.batch(list(range(start, min(start + batch, len(dataset)))), device)
        pred = model(x[:, 0:3], use_refine=True, detach_physics=True)["pred"]
        mse = (pred - x[:, 3:6]).square().flatten(1).mean(1).clamp(min=1e-12)
        ps.extend((-10 * mse.log10()).tolist())
        if with_ssim:
            ss.extend(batch_ssim(pred, x[:, 3:6]).tolist())
    model.train()
    return {"psnr": float(np.mean(ps)), "ssim": float(np.mean(ss)) if ss else 0.0, "n": len(ps)}


# --------------------------------------------------------------------------- self test
def selftest(args) -> None:
    device = torch.device("cuda")
    for split in ("val", "train"):
        if not (CACHE_DIR / f"shiq200_{split}.pt").exists():
            build_cache(split)
    from mvbrdf_shr.data.shiq_adapter import SHIQAdapter

    val = RamSHIQ("val")
    adapter = SHIQAdapter(SHIQ, 200, "val", augment=False)
    worst = 0.0
    for k in (0, 137, 499):
        s = adapter[k]
        row = val.x[k].float().div(255.0)
        worst = max(worst, float((row[0:3] - s.image).abs().max()), float((row[3:6] - s.image_clean).abs().max()),
                    float((row[6:9] - s.specular_gt).abs().max()), float((row[9:10] - s.mask_gt).abs().max()))
    print(f"[selftest] cache vs adapter: n_val={len(val)} max abs diff over 3 samples = {worst:.2e}")

    # the generative rule the light-axis augmentation relies on, and the resampler itself
    tr = RamSHIQ("train")
    x = tr.x[:600].float().div(255.0)
    rule = float(((x[:, 3:6] + x[:, 6:9]).clamp(0, 1) - x[:, 0:3]).abs().max())
    gen = torch.Generator(device=device).manual_seed(0)
    y = x[:8].to(device).clone()
    y, _ = resample_light(y, 1.0, 1.0, 0.0, gen)                      # p_sweep = 0: nothing changes
    same = float((y - x[:8].to(device)).abs().max())
    y = x[:8].to(device).clone()
    y, lam = resample_light(y, args.lam_min, args.lam_max, 1.0, gen)   # fully re-lit
    clipped = float((y[:, 0:3] - (y[:, 3:6] + lam.view(-1, 1, 1, 1) * x[:8, 6:9].to(device)).clamp(0, 1)).abs().max())
    print(f"[selftest] max |clip(D+S)-A| on 600 train images = {rule:.2e}; p_sweep=0 changes the batch by {same:.2e}; "
          f"re-lit images reproduce clip(D+lam*S) to {clipped:.2e} (lam range {float(lam.min()):.2f}..{float(lam.max()):.2f})")
    del x

    # checkpointed DHAN forward equals the original forward
    model = build_model(args, device)
    model.eval()
    img = val.batch([0, 1, 2], device)
    with torch.no_grad():
        geom = model.geometry(img[:, 0:3])
        mat = model.material(img[:, 0:3], geom.normal)
        msk = torch.zeros(3, 1, 200, 200, device=device)
        y0 = model.restorer.original_forward(img[:, 0:3], img[:, 3:6], msk, geom.normal, mat.albedo)
        y1 = model.restorer(img[:, 0:3], img[:, 3:6], msk, geom.normal, mat.albedo)
    print(f"[selftest] checkpointed vs original DHAN forward: max abs diff = {float((y0 - y1).abs().max()):.2e}")
    del model
    torch.cuda.empty_cache()

    # throughput and peak memory per batch size (a batch that exceeds the memory cap is reported, not retried)
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type="vgg").to(device)
    weights = make_weights(args)
    for bs in args.profile_batches:
        model, opt = build_model(args, device), None
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        times = []
        try:
            for it in range(8):
                x = tr.batch([(k * 7 + it * 101) % len(tr) for k in range(bs)], device)
                x = augment_random(x, gen)
                if args.aug == "sweep":
                    x, _ = resample_light(x, args.lam_min, args.lam_max, args.p_sweep, gen)
                torch.cuda.synchronize()
                t0 = time.time()
                out = model(x[:, 0:3], use_refine=True, detach_physics=True)
                loss, _ = total_loss(out, image_clean=x[:, 3:6], mask_gt=x[:, 9:10], weights=weights,
                                     specular_gt=x[:, 6:9], lpips_fn=lpips_fn)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                torch.cuda.synchronize()
                if it >= 3:
                    times.append(time.time() - t0)
            dt = float(np.mean(times))
            print(f"[selftest] aug={args.aug} batch={bs}: {dt * 1000:.0f} ms/step, peak "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB -> 12k steps = {dt * 12000 / 3600:.1f} h", flush=True)
        except torch.cuda.OutOfMemoryError as exc:
            print(f"[selftest] aug={args.aug} batch={bs}: out of memory under the cap "
                  f"({args.mem_fraction:.2f} of the device) after {len(times) + 4} steps: {str(exc)[:120]}", flush=True)
        del model, opt, out, loss
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


# --------------------------------------------------------------------------- training
def make_weights(args) -> LossWeights:
    """``default`` is the archived r3 recipe (L1 + SSIM + gradient, highlights weighted 4x, LPIPS + FFT, no MSE term).
    ``psnr`` keeps L1 and SSIM as anchors and adds a dominant plain MSE on the whole image with unit highlight weight."""
    if args.objective == "psnr":
        base = dict(refine=0.5, refine_ssim=0.4, refine_grad=0.0, refine_mse=20.0, hl_weight=1.0)
    else:
        base = dict(refine=2.5, refine_ssim=1.2, refine_grad=0.4, refine_mse=0.0, hl_weight=4.0)
    return LossWeights(photo=0.2, diffuse=0.8, cons=0.02, mask=0.3, smooth=0.001, specular=2.0, coarse=1.5,
                       mask_pred=0.5, refine_lpips=args.lpips, refine_fft=args.fft, **base)


def train(args) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    out_dir = HERE / "outputs" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    tr, val = RamSHIQ("train"), RamSHIQ("val")
    model = build_model(args, device)
    weights = make_weights(args)
    lpips_fn = None
    if args.lpips > 0:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type="vgg").to(device)
    others = [p for k, p in model.named_parameters() if not k.startswith(("restorer", "decomposer"))]
    opt = torch.optim.AdamW([{"params": others, "lr": args.lr * 0.2},
                             {"params": list(model.restorer.parameters()) + list(model.decomposer.parameters()), "lr": args.lr}],
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    gen = torch.Generator(device=device).manual_seed(args.seed + 1)
    cfg = vars(args)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    m0 = evaluate(model, val, device, with_ssim=False)
    print(f"[{args.run}] init val PSNR={m0['psnr']:.3f}  train={len(tr)} val={len(val)}", flush=True)
    best, history = {"psnr": -1.0, "step": -1}, []
    model.train()
    order, pos, t0 = torch.randperm(len(tr)), 0, time.time()
    for step in range(args.steps):
        if pos + args.batch > len(tr):
            order, pos = torch.randperm(len(tr)), 0
        index = order[pos:pos + args.batch].tolist()
        pos += args.batch
        x = tr.batch(index, device)
        x = augment_legacy(x, index) if args.aug == "legacy" else augment_random(x, gen)
        if args.aug == "sweep":
            x, _ = resample_light(x, args.lam_min, args.lam_max, args.p_sweep, gen)
        out = model(x[:, 0:3], use_refine=True, detach_physics=True)
        loss, logs = total_loss(out, image_clean=x[:, 3:6], mask_gt=x[:, 9:10], weights=weights,
                                specular_gt=x[:, 6:9], lpips_fn=lpips_fn)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 100 == 0:
            print(f"[{args.run}] step {step + 1}/{args.steps} loss={logs['total']:.4f} {(time.time() - t0) / (step + 1):.3f}s/it "
                  f"peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB", flush=True)
        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            m = evaluate(model, val, device)
            history.append({"step": step + 1, **m})
            flag = ""
            if m["psnr"] > best["psnr"] + 0.005:
                best = {**m, "step": step + 1}
                torch.save({"model": model.state_dict(), "metrics": best, "cfg": cfg}, out_dir / "best.pt")
                flag = " *"
            (out_dir / "history.json").write_text(json.dumps({"best": best, "history": history}, indent=2), encoding="utf-8")
            print(f"[{args.run}] step {step + 1} val PSNR={m['psnr']:.3f} SSIM={m['ssim']:.4f} (best {best['psnr']:.3f} @ {best['step']}){flag}", flush=True)

    report = {"run": args.run, "val_best": best, "config": cfg}
    if args.eval_test:
        state = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        strict = evaluate(model, RamSHIQ("test"), device)
        both = torch.cat([val.x, RamSHIQ("test").x])
        full_set = RamSHIQ.__new__(RamSHIQ)
        full_set.x = both
        report["test_strict_500"] = strict
        report["test_full_1000"] = evaluate(model, full_set, device)
        print(f"[{args.run}] TEST strict PSNR={strict['psnr']:.3f} SSIM={strict['ssim']:.4f} | "
              f"full PSNR={report['test_full_1000']['psnr']:.3f}", flush=True)
    (out_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "config"}), flush=True)


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--mem-fraction", type=float, default=0.80,
                   help="cap on this process's CUDA memory; WDDM would otherwise spill into system RAM and stall")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--eval-every", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--aug", choices=["legacy", "geo", "sweep"], default="sweep")
    p.add_argument("--lam-min", type=float, default=0.5)
    p.add_argument("--lam-max", type=float, default=2.0)
    p.add_argument("--p-sweep", type=float, default=0.5)
    p.add_argument("--lpips", type=float, default=0.5)
    p.add_argument("--fft", type=float, default=0.15)
    p.add_argument("--objective", choices=["default", "psnr"], default="default")
    p.add_argument("--init", default="", help="full-model checkpoint to start from (default: the original two-stage init)")
    p.add_argument("--eval-test", action="store_true")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--profile-batches", type=int, nargs="*", default=[6, 8, 12])
    return p.parse_args()


if __name__ == "__main__":
    args = parse()
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction, 0)
    selftest(args) if args.selftest else train(args)
