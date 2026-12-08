"""In-domain training and evaluation of the current single-image branch on the public paired sets.

Datasets, splits and metrics follow the project's cross-dataset protocol (scripts/train_paired_pro.py,
scripts/eval_paired_dataset.py, outputs/v2/external_ft_summary.json), so the numbers line up with the
recorded baseline results:

    NSH   train 12295 / eval 103 / test 360
    SSHR  train = official train list without its last 512 samples, val = those 512,
          test = the first 2000 of the test list; tone-corrected targets
    PSD   group split of the archive: train / val / ft_test (held-out groups); "full" = every group

Recipes:
    matched   the protocol the baselines were fine-tuned with: 1000 steps, batch 4, AdamW lr 5e-5, no augmentation
    full      the R1_geo recipe: restorer and decomposer at lr, everything else at 0.2 lr, LPIPS + FFT, flip / rotation

Writes outputs_pub/<run>/{best.pt, history.json, results.json}.  Model selection uses the validation split only;
the test split is scored for the selected checkpoint (or for --init when --eval-only is given).

    pub_train.py --dataset nsh --run ZS_nsh --eval-only --eval-splits val --mem-fraction 0.12
    pub_train.py --dataset nsh --run FTm_nsh --recipe matched
    pub_train.py --dataset nsh --run FTf_nsh --recipe full --steps 6000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
PROJ = Path("/mnt/g/SpecularReflectionRemoving/mvbrdf_shr")
for folder in (PROJ, PROJ / "scripts", HERE.parent / "光强响应学习实验_v1"):
    sys.path.insert(0, str(folder))

from eval_paired_dataset import batch_psnr, batch_ssim  # noqa: E402  (the project's metric definitions)
from lrc_train import augment_random, checkpointed_dhan_forward  # noqa: E402
from mvbrdf_shr.data import NSHAdapter, PSDAdapter, SSHRAdapter, collate_batch  # noqa: E402
from mvbrdf_shr.losses_pro import LossWeights, total_loss  # noqa: E402
from mvbrdf_shr.models.pipeline_pro import MVBRDFSHRPro  # noqa: E402

RAW = Path("/mnt/g/SpecularReflectionRemoving/data/raw")
DEFAULT_INIT = HERE.parent / "光强响应学习实验_v1" / "outputs" / "R1_geo" / "best.pt"
DEFAULTS = {"matched": dict(steps=1000, lr=5e-5), "full": dict(steps=6000, lr=2e-4)}


def nsh_train(root, size: int):
    """NSH's training folder holds files whose content is all zeros (e.g. 00561.JPG); keep the pairs whose two files
    start with the JPEG marker.  The scan is cached next to this script."""
    cache = HERE / "nsh_train_ok.json"
    base = NSHAdapter(root, size, "train")
    if cache.exists():
        keep = json.loads(cache.read_text())
    else:
        keep = []
        for i, (a, d) in enumerate(base.pairs):
            with open(a, "rb") as f:
                ok = f.read(2) == b"\xff\xd8"
            with open(d, "rb") as f:
                ok = ok and f.read(2) == b"\xff\xd8"
            if ok:
                keep.append(i)
        cache.write_text(json.dumps(keep))
    return Subset(base, keep), len(keep)


class Safe(torch.utils.data.Dataset):
    """Training wrapper: an unreadable sample is replaced by the next one instead of ending the run."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        for _ in range(16):
            try:
                return self.base[i]
            except Exception as error:  # noqa: BLE001 - any decode error means: try the next sample
                print(f"skipping unreadable sample {i}: {error}", flush=True)
                i = (i + 1) % len(self.base)
        raise RuntimeError("16 unreadable samples in a row")


def make_sets(name: str, size: int, val_size: int = 512):
    """train, val, test, full - the full set is None where test already covers everything."""
    if name == "nsh":
        root = RAW / "NSH_extracted"
        train, n = nsh_train(root, size)
        print(f"NSH train: {n} of {len(train.dataset)} pairs readable", flush=True)
        return (train, NSHAdapter(root, size, "val"), NSHAdapter(root, size, "test"), None)
    if name == "sshr":
        root = RAW / "SSHR_extracted"
        whole = SSHRAdapter(root, size, "train", tone_corrected=True)
        n = min(val_size, max(1, len(whole) // 20))
        test = SSHRAdapter(root, size, "test", tone_corrected=True)
        return (Subset(whole, range(len(whole) - n)), Subset(whole, range(len(whole) - n, len(whole))),
                Subset(test, range(min(2000, len(test)))), test)
    root = RAW / "PSD_extracted"
    return (PSDAdapter(root, size, "train"), PSDAdapter(root, size, "val"),
            PSDAdapter(root, size, "ft_test"), PSDAdapter(root, size, "test"))


def loader(dataset, batch: int, shuffle: bool, workers: int):
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=workers, pin_memory=True,
                      collate_fn=collate_batch, drop_last=shuffle)


def tone_fit(tensor: torch.Tensor, clean: torch.Tensor, flat: torch.Tensor):
    """Oracle global tone correction: per-channel gain / offset from tensor to the target on the highlight-free
    pixels of the batch, then the per-image PSNR after applying it.  How much of the error is a global tone shift."""
    gain, offset = [], []
    sel = flat[:, 0]  # (B, H, W): a (B, 1, H, W) mask would broadcast against (B, H, W) into (B, B, H, W)
    for c in range(3):
        x, y = tensor[:, c][sel], clean[:, c][sel]
        var = x.var()
        g = (x * y).mean() - x.mean() * y.mean()
        gain.append(g / var if var > 1e-8 else torch.ones((), device=tensor.device))
        offset.append(y.mean() - gain[-1] * x.mean())
    corrected = (tensor * torch.stack(gain)[None, :, None, None] + torch.stack(offset)[None, :, None, None]).clamp(0, 1)
    return torch.stack(gain), torch.stack(offset), batch_psnr(corrected, clean)


@torch.inference_mode()
def evaluate(model, dataset, device, batch: int = 8, workers: int = 6, diag: bool = False) -> dict:
    """Mean per-image PSNR / SSIM exactly as scripts/eval_paired_dataset.py computes them."""
    model.eval()
    score = {"psnr": [], "ssim": [], "input_psnr": [], "input_ssim": []}
    extra = {k: [] for k in ("pred_gain", "pred_offset", "pred_psnr_affine", "input_gain", "input_offset", "input_psnr_affine")}
    for b in loader(dataset, batch, False, workers):
        image = b.image.to(device, non_blocking=True)
        clean = b.image_clean.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda"):
            pred = model(image, use_refine=True, detach_physics=True)["pred"]
        pred = pred.float().clamp(0, 1)
        for key, value in (("psnr", batch_psnr(pred, clean)), ("ssim", batch_ssim(pred, clean)),
                           ("input_psnr", batch_psnr(image, clean)), ("input_ssim", batch_ssim(image, clean))):
            score[key] += value.cpu().tolist()
        if diag:
            flat = (image - clean).mean(1, keepdim=True) <= 0.05  # no highlight in the target's terms
            for name, tensor in (("pred", pred), ("input", image)):
                g, o, p = tone_fit(tensor, clean, flat)
                extra[f"{name}_gain"].append(g.cpu().numpy())
                extra[f"{name}_offset"].append(o.cpu().numpy())
                extra[f"{name}_psnr_affine"] += p.cpu().tolist()
    out = {"n": len(score["psnr"]), **{k: float(np.mean(v)) for k, v in score.items()}}
    if diag:
        out["pred_gain"] = np.mean(extra["pred_gain"], axis=0).round(4).tolist()
        out["pred_offset"] = np.mean(extra["pred_offset"], axis=0).round(4).tolist()
        out["input_gain"] = np.mean(extra["input_gain"], axis=0).round(4).tolist()
        for k in ("pred_psnr_affine", "input_psnr_affine"):
            out[k] = float(np.mean(extra[k]))
    return out


def line(run: str, name: str, m: dict) -> str:
    text = (f"[{run}] {name}: {m['n']} images  PSNR {m['psnr']:.3f}  SSIM {m['ssim']:.4f}  "
            f"| input {m['input_psnr']:.3f} / {m['input_ssim']:.4f}")
    if "pred_gain" in m:
        text += (f"  | tone: prediction gain {m['pred_gain']}, PSNR after an oracle tone fit {m['pred_psnr_affine']:.3f}"
                 f" (input {m['input_psnr_affine']:.3f})")
    return text


def build_model(size: int, init, device, checkpointed: bool):
    model = MVBRDFSHRPro(resolution=size, base_ch=48, restorer_base=96, restorer_kind="dhan").to(device)
    if checkpointed:
        model.restorer.forward = checkpointed_dhan_forward.__get__(model.restorer)
    state = torch.load(init, map_location=device, weights_only=False)
    print("init", init, model.load_state_dict(state["model"], strict=True), flush=True)
    return model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=("nsh", "sshr", "psd"), required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--init", default=str(DEFAULT_INIT), help="full-model checkpoint to start from")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--recipe", choices=("matched", "full"), default="full")
    p.add_argument("--steps", type=int, default=0, help="0 = recipe default (matched 1000, full 6000)")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=0, help="micro-batches per step; 0 = enough to keep two 256 px images at most")
    p.add_argument("--lr", type=float, default=0.0, help="0 = recipe default (matched 5e-5, full 2e-4)")
    p.add_argument("--lpips", type=float, default=0.5)
    p.add_argument("--fft", type=float, default=0.15)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--eval-batch", type=int, default=8)
    p.add_argument("--mem-fraction", type=float, default=0.55)
    p.add_argument("--eval-only", action="store_true", help="score --init, no training")
    p.add_argument("--diag", action="store_true", default=True,
                   help="also report the oracle global tone correction of prediction and input (on by default)")
    p.add_argument("--eval-splits", default="val,test", help="comma list from val, test, full")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction, 0)
    out_dir = HERE / "outputs_pub" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = [s for s in args.eval_splits.split(",") if s]
    train_set, val_set, test_set, full_set = make_sets(args.dataset, args.size)
    sets = {"val": val_set, "test": test_set, "full": full_set}
    print(f"[{args.run}] {args.dataset} size {args.size}: train {len(train_set)}, " + ", ".join(f"{k} {len(v)}" for k, v in sets.items() if v is not None), flush=True)

    steps = args.steps or DEFAULTS[args.recipe]["steps"]
    lr = args.lr or DEFAULTS[args.recipe]["lr"]
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg.update(steps=steps, lr=lr)
    model = build_model(args.size, args.init, device, checkpointed=not args.eval_only)
    report = {"run": args.run, "dataset": args.dataset, "recipe": None if args.eval_only else args.recipe, "config": cfg}

    if args.eval_only:
        for name in splits:
            if sets[name] is not None:
                report[name] = evaluate(model, sets[name], device, args.eval_batch, args.workers, args.diag)
                print(line(args.run, name, report[name]), flush=True)
        (out_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return

    if args.recipe == "matched":
        weights = LossWeights(photo=0.1, diffuse=0.8, refine=1.5, refine_mse=8.0, refine_ssim=0.5, refine_grad=0.2,
                              specular=2.0, coarse=1.0, mask_pred=0.3, mask_dice=0.2, hl_weight=2.0, smooth=0.001)
        groups, lpips_fn = [{"params": model.parameters(), "lr": lr}], None
    else:
        weights = LossWeights(photo=0.2, diffuse=0.8, cons=0.02, mask=0.3, smooth=0.001, specular=2.0, coarse=1.5,
                              mask_pred=0.5, refine_lpips=args.lpips, refine_fft=args.fft,
                              refine=2.5, refine_ssim=1.2, refine_grad=0.4, refine_mse=0.0, hl_weight=4.0)
        others = [q for k, q in model.named_parameters() if not k.startswith(("restorer", "decomposer"))]
        groups = [{"params": others, "lr": lr * 0.2},
                  {"params": list(model.restorer.parameters()) + list(model.decomposer.parameters()), "lr": lr}]
        lpips_fn = None
        if args.lpips > 0:
            from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
            lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type="vgg").to(device)
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    gen = torch.Generator(device=device).manual_seed(args.seed + 1)

    report["init_val"] = evaluate(model, val_set, device, args.eval_batch, args.workers, args.diag)
    print(f"[{args.run}] init val PSNR {report['init_val']['psnr']:.3f} SSIM {report['init_val']['ssim']:.4f}", flush=True)
    best, history = {"psnr": -1.0, "step": -1}, []
    # One optimizer step still consumes --batch images, but in micro-batches of two 256 px images at most: a full
    # batch of 4 at 256 px ran out of memory in the first step (the SHIQ recipe fits 3 images at 200 px).
    accum = args.accum or max(1, -(-args.batch * args.size * args.size // (2 * 256 * 256)))
    micro = args.batch // accum
    cfg.update(accum=accum, micro_batch=micro)
    print(f"[{args.run}] {micro} images x {accum} micro-batches per step", flush=True)
    train_loader = loader(Safe(train_set), micro, True, args.workers)
    it, t0 = iter(train_loader), time.time()
    model.train()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        shown = 0.0
        for _ in range(accum):
            try:
                b = next(it)
            except StopIteration:
                it = iter(train_loader)
                b = next(it)
            x = torch.cat([b.image, b.image_clean, b.specular_gt, b.mask_gt], 1).to(device, non_blocking=True)
            if args.recipe == "full":
                x = augment_random(x, gen)
            out = model(x[:, 0:3], use_refine=True, detach_physics=True)
            loss, logs = total_loss(out, image_clean=x[:, 3:6], mask_gt=x[:, 9:10], weights=weights,
                                    specular_gt=x[:, 6:9], lpips_fn=lpips_fn)
            (loss / accum).backward()
            shown += logs["total"] / accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 100 == 0:
            print(f"[{args.run}] step {step + 1}/{steps} loss={shown:.4f} {(time.time() - t0) / (step + 1):.3f}s/it "
                  f"peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB", flush=True)
        if (step + 1) % args.eval_every == 0 or step == steps - 1:
            m = evaluate(model, val_set, device, args.eval_batch, args.workers)
            model.train()
            history.append({"step": step + 1, **m})
            flag = ""
            if m["psnr"] > best["psnr"] + 0.005:
                best = {**m, "step": step + 1}
                torch.save({"model": model.state_dict(), "metrics": best, "cfg": cfg}, out_dir / "best.pt")
                flag = " *"
            (out_dir / "history.json").write_text(json.dumps({"best": best, "history": history}, indent=2), encoding="utf-8")
            print(f"[{args.run}] step {step + 1} val PSNR {m['psnr']:.3f} SSIM {m['ssim']:.4f} "
                  f"(best {best['psnr']:.3f} @ {best['step']}){flag}", flush=True)

    report["val_best"] = best
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=False)["model"])
    for name in splits:
        if name != "val" and sets[name] is not None:
            report[name] = evaluate(model, sets[name], device, args.eval_batch, args.workers, args.diag)
            print(line(args.run, name, report[name]), flush=True)
    (out_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "config"}), flush=True)


if __name__ == "__main__":
    main()
