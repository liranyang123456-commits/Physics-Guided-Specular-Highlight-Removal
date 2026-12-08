"""SHIQ push: the five levers of the plan, each a switch; every run starts from a full checkpoint (default R1_geo).

  --steps N --batch B --accum A   optimizer steps and SHIQ images per step (the B images go through in A micro-batches)
  --ema D                          moving average of the weights (0 = off).  Raw and averaged weights are both
                                   validated and the better one is kept.
  --nsh K                          K NSH training images (whole frame resized to --nsh-size) next to the SHIQ batch
                                   of every step: one model for both real capture sets.
  --out-form remove                the restorer predicts the specular layer S in [0, A] and a per-image affine tone,
                                   pred = tone(A - S), instead of adding a free residual: pred = A + r.
  --out-weight W                   extra L1 on the pixels outside the highlight mask.
  --sat-mask                       per-channel saturation indicator as an extra input of the restorer's physics branch.
  --sat-weight W                   extra L1 on the saturated highlight pixels.
  --hard A                         draw SHIQ training images with a probability ~ (specular share)^A instead of uniformly.
  --spec-scale C                   JSHDR's attenuation / boosting augmentation (CVPR'21 §5.4): rescale the specular layer
                                   of the training inputs by a log-uniform factor in [1/C, C]; 0 = off.
  --no-phys                        zero and freeze the restorer's physics side branch (what does the conditioning add?).
  --attach-phys                    let the removal loss train the physics heads too (detached by default).

Every validation prints the SHIQ PSNR per band of "share of the light that is specular" (sum S / sum A): 0-2%, 2-5%,
5-10%, 10-20%, above 20%.  R1_geo is at 41.0 / 35.0 / 32.9 / 29.7 / 29.1 there and JSHDR at 40.0 / 37.3 / 36.8 / 35.3 /
34.9: the whole gap sits in the images with strong highlights.

The shared package is imported read-only; the restorer's forward is replaced on the instance only.  Model selection
uses the SHIQ validation half (and, with --nsh, reports the NSH validation split).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "光强响应学习实验_v1"))

from lrc_train import RamSHIQ, _ckpt_seq, augment_random, batch_ssim, make_weights  # noqa: E402
from mvbrdf_shr.data import NSHAdapter  # noqa: E402
from mvbrdf_shr.losses_pro import total_loss  # noqa: E402
from mvbrdf_shr.models.pipeline_pro import MVBRDFSHRPro  # noqa: E402

DEFAULT_INIT = HERE.parent / "光强响应学习实验_v1" / "outputs" / "R1_geo" / "best.pt"
NSH_ROOT = Path("/mnt/g/SpecularReflectionRemoving/data/raw/NSH_extracted")


# --------------------------------------------------------------------------- restorer forward
def push_forward(self, image, diffuse=None, mask=None, normal=None, albedo=None):
    """The checkpointed DHANRestorer forward with the optional changes switched on by build().

    sat : a per-channel indicator of clipped input values is appended to the physics side branch (albedo, normal,
          mask).  A clipped channel carries no information beyond "at least 1"; the diffuse value there has to come
          from the other channels and the neighbourhood.
    form "remove": the last features predict S = A * sigmoid(u), the light that has to come out, and a per-image
          affine tone; pred = tone(A - S).  Nothing can be brightened pixel-wise.
    """
    p = self.proc
    with torch.autocast(device_type="cuda", enabled=False):
        image = image.float()
        b, _, h, w = image.shape
        feat = p.patch_embed(image)
        alb = torch.zeros(b, 3, h, w, device=image.device) if albedo is None else albedo.float()
        if normal is None:
            nrm = torch.zeros(b, 3, h, w, device=image.device)
            nrm[:, 2] = 1.0
        else:
            nrm = normal.float()
        msk = torch.zeros(b, 1, h, w, device=image.device) if mask is None else mask.float()
        parts = [alb, nrm, msk]
        if self.push_sat:
            parts.append((image >= self.push_sat_level).float())
        feat = feat + self.phys_fuse(torch.cat(parts, dim=1))
        e1 = _ckpt_seq(p.encoder_level1, feat)
        e2 = _ckpt_seq(p.encoder_level2, p.down1_2(e1))
        e3 = _ckpt_seq(p.encoder_level3, p.down2_3(e2))
        latent = _ckpt_seq(p.bottleneck, e3)
        d3 = _ckpt_seq(p.decoder_level3, p.reduce_chan_level3(torch.cat([latent, e3], dim=1)))
        d2 = _ckpt_seq(p.decoder_level2, p.reduce_chan_level2(torch.cat([p.up3_2(d3), e2], dim=1)))
        d1 = _ckpt_seq(p.decoder_level1, p.reduce_chan_level1(torch.cat([p.up2_1(d2), e1], dim=1)))
        ref = _ckpt_seq(p.refinement, d1)
        if self.push_form == "remove":
            spec = image * torch.sigmoid(self.s_head(ref))
            self.last_spec = spec
            t = self.tone_head(ref.mean((2, 3)))
            gain = 1 + 0.25 * torch.tanh(t[:, :3])
            offset = 0.1 * torch.tanh(t[:, 3:])
            return (gain[:, :, None, None] * (image - spec) + offset[:, :, None, None]).clamp(0, 1)
        return (p.output(ref) + image).clamp(0, 1)


def build(args, device):
    model = MVBRDFSHRPro(resolution=200, base_ch=48, restorer_base=96, restorer_kind="dhan").to(device)
    if not getattr(args, "skip_init_load", False):  # evaluation loads a checkpoint of another form afterwards
        state = torch.load(args.init, map_location=device, weights_only=False)
        print("init", args.init, model.load_state_dict(state["model"], strict=True), flush=True)
    r = model.restorer
    dim = r.phys_fuse.out_channels
    if args.sat_mask:
        old = r.phys_fuse
        new = torch.nn.Conv2d(old.in_channels + 3, old.out_channels, 1, bias=True)
        with torch.no_grad():  # the old behaviour is kept exactly: the new input channels start at zero weight
            new.weight.zero_()
            new.weight[:, : old.in_channels] = old.weight
            new.bias.copy_(old.bias)
        r.phys_fuse = new.to(device)
    if getattr(args, "no_phys", False):  # the restorer sees the image only: what does its physics conditioning contribute?
        with torch.no_grad():
            r.phys_fuse.weight.zero_()
            r.phys_fuse.bias.zero_()
        r.phys_fuse.weight.requires_grad_(False)
        r.phys_fuse.bias.requires_grad_(False)
    if args.out_form == "remove":
        r.s_head = torch.nn.Conv2d(dim, 3, 3, padding=1)
        torch.nn.init.zeros_(r.s_head.weight)
        torch.nn.init.constant_(r.s_head.bias, -4.0)  # S = 1.8% of A at the start: the clean regions stay put
        r.tone_head = torch.nn.Linear(dim, 6)
        torch.nn.init.zeros_(r.tone_head.weight)
        torch.nn.init.zeros_(r.tone_head.bias)
        r.s_head, r.tone_head = r.s_head.to(device), r.tone_head.to(device)
    r.push_form, r.push_sat, r.push_sat_level = args.out_form, args.sat_mask, args.sat_level
    r.forward = push_forward.__get__(r)
    return model


# --------------------------------------------------------------------------- moving average
class EMA:
    def __init__(self, model, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.named_parameters()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.named_parameters():
            self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def swap(self, model):
        for k, v in model.named_parameters():
            tmp = v.detach().clone()
            v.copy_(self.shadow[k])
            self.shadow[k] = tmp

    def state(self, model) -> dict:
        return {**model.state_dict(), **self.shadow}


# --------------------------------------------------------------------------- NSH
class NSHFrames(Dataset):
    """NSH pairs with the whole frame resized to `size` (the evaluation protocol does the same at 256).  The JPEG is
    decoded at a reduced size when that is enough for the target (3120 x 2080 -> 200 takes a fifth of the time)."""

    def __init__(self, split: str, size: int, fast: bool = True):
        self.pairs = NSHAdapter(NSH_ROOT, size, split).pairs
        self.size, self.fast = size, fast

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        try:
            a, d = (self._read(p) for p in self.pairs[i])
        except OSError:
            return self[(i + 1) % len(self)]
        s = (a - d).clamp(min=0)
        return torch.cat([a, d, s, (s.mean(0, keepdim=True) > 0.02).float()], 0)

    def _read(self, path):
        with Image.open(path) as im:
            if self.fast:
                im.draft("RGB", (2 * self.size, 2 * self.size))
            im = im.convert("RGB").resize((self.size, self.size), Image.BILINEAR)
            return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float().div_(255)


@torch.no_grad()
def evaluate_nsh(model, frames, device, batch: int = 8) -> dict:
    model.eval()
    ps, ss = [], []
    for start in range(0, len(frames), batch):
        x = frames[start:start + batch].to(device)
        pred = model(x[:, 0:3], use_refine=True, detach_physics=True)["pred"]
        mse = (pred - x[:, 3:6]).square().flatten(1).mean(1).clamp(min=1e-12)
        ps.extend((-10 * mse.log10()).tolist())
        ss.extend(batch_ssim(pred, x[:, 3:6]).tolist())
    return {"psnr": float(np.mean(ps)), "ssim": float(np.mean(ss)), "n": len(ps)}


SHARE_EDGES = (0.0, 0.02, 0.05, 0.10, 0.20, 1e9)  # of the light of an image that is specular: sum S / sum A


@torch.no_grad()
def evaluate_bins(model, val, device, energy, batch: int = 16) -> dict:
    """SHIQ validation PSNR / SSIM (as lrc_train.evaluate) plus the mean PSNR per specular-share band: the current
    model loses to JSHDR only on images with strong highlights, so that is the number to watch."""
    model.eval()
    ps, ss = [], []
    for start in range(0, len(val), batch):
        x = val.batch(list(range(start, min(start + batch, len(val)))), device)
        pred = model(x[:, 0:3], use_refine=True, detach_physics=True)["pred"]
        mse = (pred - x[:, 3:6]).square().flatten(1).mean(1).clamp(min=1e-12)
        ps.extend((-10 * mse.log10()).tolist())
        ss.extend(batch_ssim(pred, x[:, 3:6]).tolist())
    ps = np.asarray(ps)
    bands = [float(ps[(energy >= lo) & (energy < hi)].mean()) for lo, hi in zip(SHARE_EDGES, SHARE_EDGES[1:])]
    return {"psnr": float(ps.mean()), "ssim": float(np.mean(ss)), "n": len(ps), "bands": bands}


@torch.no_grad()
def specular_share(x: torch.Tensor, device, chunk: int = 256) -> np.ndarray:
    """(N, 10, H, W) = [A3 | D3 | S3 | T1] -> per-image sum S / sum A, one chunk on the GPU at a time."""
    out = []
    for start in range(0, len(x), chunk):
        c = x[start:start + chunk].to(device).float()
        out.append((c[:, 6:9].sum((1, 2, 3)) / c[:, 0:3].sum((1, 2, 3)).clamp(min=1e-6)).cpu())
    return torch.cat(out).numpy()


# --------------------------------------------------------------------------- losses
def step_loss(model, x, weights, lpips_fn, args):
    """The R1_geo loss plus the switched-on extra terms.  x is (B, 10, H, W) = [A3 | D3 | S3 | T1]."""
    out = model(x[:, 0:3], use_refine=True, detach_physics=not args.attach_phys)
    loss, logs = total_loss(out, image_clean=x[:, 3:6], mask_gt=x[:, 9:10], weights=weights,
                            specular_gt=x[:, 6:9], lpips_fn=lpips_fn)
    pred, err = out["pred"], None
    if args.out_weight > 0 or args.sat_weight > 0:
        err = (pred - x[:, 3:6]).abs()
    if args.out_weight > 0:
        w = 1 - x[:, 9:10]
        l = (err * w).sum() / (3 * w.sum().clamp(min=1))
        loss = loss + args.out_weight * l
        logs["out"] = float(l.detach())
    if args.sat_weight > 0:
        sat = (x[:, 0:3].amax(1, keepdim=True) >= args.sat_level).float() * x[:, 9:10]
        l = (err * sat).sum() / (3 * sat.sum().clamp(min=1))
        loss = loss + args.sat_weight * l
        logs["sat"] = float(l.detach())
    if args.out_form == "remove" and args.remove_spec_weight > 0:
        l = (model.restorer.last_spec - x[:, 6:9]).abs().mean()
        loss = loss + args.remove_spec_weight * l
        logs["removed"] = float(l.detach())
    return loss, logs


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--init", default=str(DEFAULT_INIT))
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--batch", type=int, default=3)
    p.add_argument("--accum", type=int, default=1, help="micro-batches per optimizer step")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lpips", type=float, default=0.5)
    p.add_argument("--fft", type=float, default=0.15)
    p.add_argument("--objective", choices=("default", "psnr"), default="default")
    p.add_argument("--ema", type=float, default=0.0)
    p.add_argument("--eval-every", type=int, default=400)
    p.add_argument("--nsh", type=int, default=0)
    p.add_argument("--nsh-size", type=int, default=200)
    p.add_argument("--out-form", choices=("residual", "remove"), default="residual")
    p.add_argument("--remove-spec-weight", type=float, default=1.0, help="L1 between the removed layer and SHIQ's S")
    p.add_argument("--out-weight", type=float, default=0.0)
    p.add_argument("--sat-mask", action="store_true")
    p.add_argument("--sat-weight", type=float, default=0.0)
    p.add_argument("--sat-level", type=float, default=0.99)
    p.add_argument("--hard", type=float, default=0.0,
                   help="draw SHIQ training images with a probability ~ (specular share)^hard instead of uniformly")
    p.add_argument("--spec-scale", type=float, default=0.0,
                   help="rescale the specular layer of the training inputs by a log-uniform factor in [1/C, C] (JSHDR's augmentation)")
    p.add_argument("--no-phys", action="store_true", help="zero and freeze the restorer's physics side branch")
    p.add_argument("--attach-phys", action="store_true",
                   help="let the removal loss train the physics heads too (they are detached by default)")
    p.add_argument("--select", choices=("shiq", "sum"), default="shiq",
                   help="shiq: best SHIQ val PSNR; sum: SHIQ val + NSH val PSNR (one model for both)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mem-fraction", type=float, default=0.55)
    return p.parse_args()


def train(args) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction, 0)
    out_dir = HERE / "outputs_push" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    tr, val = RamSHIQ("train"), RamSHIQ("val")
    nsh_val = None
    if args.nsh:
        frames = NSHFrames("val", 256, fast=False)  # the evaluation protocol's decoding
        nsh_val = torch.stack([frames[i] for i in range(len(frames))])
        print(f"NSH val: {len(frames)} images at 256", flush=True)
    model = build(args, device)
    energy_val, energy_tr = specular_share(val.x, device), specular_share(tr.x, device)
    print("SHIQ val images by specular share:",
          " | ".join(f"{100 * ((energy_val >= lo) & (energy_val < hi)).mean():.0f}%" for lo, hi in zip(SHARE_EDGES, SHARE_EDGES[1:])), flush=True)
    weights = make_weights(args)
    lpips_fn = None
    if args.lpips > 0:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type="vgg").to(device)
    trained = [q for q in model.parameters() if q.requires_grad]
    others = [q for k, q in model.named_parameters() if q.requires_grad and not k.startswith(("restorer", "decomposer"))]
    main = [q for k, q in model.named_parameters() if q.requires_grad and k.startswith(("restorer", "decomposer"))]
    opt = torch.optim.AdamW([{"params": others, "lr": args.lr * 0.2}, {"params": main, "lr": args.lr}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    gen = torch.Generator(device=device).manual_seed(args.seed + 1)
    ema = EMA(model, args.ema) if args.ema > 0 else None
    micro = args.batch // args.accum
    nsh_iter, nsh_loader = None, None
    if args.nsh:
        nsh_set = NSHFrames("train", args.nsh_size)
        nsh_loader = DataLoader(nsh_set, batch_size=args.nsh, shuffle=True, num_workers=args.workers, pin_memory=True,
                                drop_last=True, persistent_workers=True, prefetch_factor=4)
        print(f"NSH train: {len(nsh_set)} images at {args.nsh_size}", flush=True)
        nsh_iter = iter(nsh_loader)
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg.update(micro_batch=micro)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def validate(which):
        m = evaluate_bins(model, val, device, energy_val)
        if nsh_val is not None:
            m["nsh"] = evaluate_nsh(model, nsh_val, device)
        m["sel"] = m["psnr"] + (m["nsh"]["psnr"] if args.select == "sum" else 0.0)
        text = f"shiq {m['psnr']:.3f}/{m['ssim']:.4f}" + (f" | nsh {m['nsh']['psnr']:.3f}/{m['nsh']['ssim']:.4f}" if "nsh" in m else "")
        print(f"[{args.run}] step {step + 1} {which:>3} {text}", flush=True)
        print(f"[{args.run}]   by specular share: " + " ".join(f"{b:6.2f}" for b in m["bands"]), flush=True)
        return m

    step = -1
    m0 = validate("raw")
    best, history = {"sel": -1.0, "step": -1}, []
    draw = lambda: torch.randperm(len(tr))  # noqa: E731
    if args.hard > 0:
        w = torch.from_numpy(np.power(np.maximum(energy_tr, 0.01), args.hard)).float()
        w = w / w.mean()
        print(f"hard sampling: draws going to images above 10% specular {100 * float(w[torch.from_numpy(energy_tr >= 0.10)].sum() / w.sum()):.0f}% "
              f"(uniform: {100 * float((energy_tr >= 0.10).mean()):.0f}%)", flush=True)
        draw = lambda: torch.multinomial(w, len(tr), replacement=True)  # noqa: E731
    order, pos, t0 = draw(), 0, time.time()
    model.train()
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            if pos + micro > len(tr):
                order, pos = draw(), 0
            x = tr.batch(order[pos:pos + micro].tolist(), device)
            pos += micro
            x = augment_random(x, gen)
            if args.spec_scale > 0:  # JSHDR's augmentation, on the SHIQ rows only (the NSH rows arrive later)
                lc = float(np.log(args.spec_scale))
                alpha = torch.exp(torch.empty(x.shape[0], 1, 1, 1, device=x.device).uniform_(-lc, lc, generator=gen))
                x = torch.cat([(x[:, 3:6] + alpha * x[:, 6:9]).clamp(0, 1), x[:, 3:10]], 1)
            if nsh_iter is not None:
                try:
                    xn = next(nsh_iter)
                except StopIteration:
                    nsh_iter = iter(nsh_loader)
                    xn = next(nsh_iter)
                x = torch.cat([x, augment_random(xn.to(device, non_blocking=True), gen)], 0)
            loss, logs = step_loss(model, x, weights, lpips_fn, args)
            (loss / args.accum).backward()
        torch.nn.utils.clip_grad_norm_(trained, 1.0)
        opt.step()
        sched.step()
        if ema is not None:
            ema.update(model)
        if (step + 1) % 100 == 0:
            print(f"[{args.run}] step {step + 1}/{args.steps} loss={logs['total']:.4f} {(time.time() - t0) / (step + 1):.3f}s/it "
                  f"peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB", flush=True)
        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            entry = {"step": step + 1, "raw": validate("raw")}
            if ema is not None:
                ema.swap(model)
                entry["ema"] = validate("ema")
                ema.swap(model)
            model.train()
            for which in ("raw", "ema"):
                if which in entry and entry[which]["sel"] > best["sel"] + 0.005:
                    best = {**entry[which], "step": step + 1, "which": which}
                    state = ema.state(model) if (which == "ema" and ema is not None) else model.state_dict()
                    torch.save({"model": state, "metrics": best, "cfg": cfg}, out_dir / "best.pt")
                    entry["star"] = which
            history.append(entry)
            (out_dir / "history.json").write_text(json.dumps({"best": best, "history": history}, indent=2), encoding="utf-8")
            print(f"[{args.run}] step {step + 1} best {best['sel']:.3f} @ {best['step']} ({best.get('which', '-')})"
                  + (" *" + entry["star"] if "star" in entry else ""), flush=True)
    torch.save({"model": model.state_dict(), "ema": ema.state(model) if ema is not None else None, "cfg": cfg}, out_dir / "last.pt")
    report = {"run": args.run, "init_val": m0, "val_best": best, "config": cfg, "seconds": time.time() - t0}
    (out_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "config"}), flush=True)


if __name__ == "__main__":
    train(parse())
